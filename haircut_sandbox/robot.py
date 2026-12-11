"""Per-robot handle: joint indexing, inverse kinematics, tool pose."""
from __future__ import annotations

import mujoco
import numpy as np

from .scene import HOME_Q
from .tools import CuttingTool


class Robot:
    def __init__(self, model: mujoco.MjModel, idx: int, tool: CuttingTool, head=None):
        self.model, self.idx, self.tool, self.head = model, idx, tool, head
        self.joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"r{idx}_j{j}") for j in range(1, 7)]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in self.joint_ids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in self.joint_ids])
        self.act_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"r{idx}_a{j}") for j in range(1, 7)])
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"r{idx}_tool")
        self.geom_ids = np.array([g for g in range(model.ngeom)
                                  if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]).startswith(f"r{idx}_")])
        self.lo = model.jnt_range[self.joint_ids, 0]
        self.hi = model.jnt_range[self.joint_ids, 1]
        self._scratch = mujoco.MjData(model)
        self._jac = np.zeros((3, model.nv))

    def tool_pos(self, data: mujoco.MjData) -> np.ndarray:
        return data.site_xpos[self.site_id].copy()

    def q(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.qpos_adr].copy()

    def solve_ik(self, data: mujoco.MjData, target: np.ndarray, approach: np.ndarray | None = None,
                 **kw) -> tuple[np.ndarray, float]:
        """IK with restarts: warm start from the current pose, and if that gets
        stuck (e.g. against a joint limit) retry from the home posture and keep
        the better solution, preferring the one closer to the current pose."""
        q0 = self.q(data)
        q, err = self._solve_ik(data, q0, target, approach, **kw)
        if err > 2e-3:
            q2, err2 = self._solve_ik(data, HOME_Q.copy(), target, approach, iters=120)
            if err2 < err:
                q, err = q2, err2
        return q, err

    def _solve_ik(self, data: mujoco.MjData, q_init: np.ndarray, target: np.ndarray,
                 approach: np.ndarray | None = None,
                 iters: int = 15, damping: float = 0.03, tol: float = 1e-3,
                 rot_weight: float = 0.5) -> tuple[np.ndarray, float]:
        """Damped-least-squares IK, warm-started from the current pose.

        Primary task: tool-tip position. If ``approach`` is given (unit vector
        pointing from the tool towards the skin), the tool axis is also aligned
        with it. Null-space terms pull towards the home posture and push arm
        links out of the head. Returns (q, residual_position_error).
        """
        sd = self._scratch
        sd.qpos[:] = data.qpos
        q = q_init.copy()
        err = np.inf
        def dls(A):  # damped pseudo-inverse
            return A.T @ np.linalg.inv(A @ A.T + damping**2 * np.eye(A.shape[0]))

        jr = np.zeros((3, self.model.nv))
        for _ in range(iters):
            sd.qpos[self.qpos_adr] = q
            mujoco.mj_kinematics(self.model, sd)
            mujoco.mj_comPos(self.model, sd)
            e = target - sd.site_xpos[self.site_id]
            err = float(np.linalg.norm(e))
            mujoco.mj_jacSite(self.model, sd, self._jac, jr, self.site_id)
            Jp, Jr = self._jac[:, self.dof_adr], jr[:, self.dof_adr]
            e_rot = np.zeros(3)
            if approach is not None:
                tool_dir = -sd.site_xmat[self.site_id].reshape(3, 3)[:, 2]  # tip points along -z
                e_rot = np.cross(tool_dir, approach)
            if err < tol and np.linalg.norm(e_rot) < 0.05:
                break
            # task priority: 1) tip position, 2) tool axis, 3) posture + head avoidance
            Jp_pinv = dls(Jp)
            dq = Jp_pinv @ e
            N = np.eye(6) - Jp_pinv @ Jp
            if approach is not None:
                JrN = Jr @ N
                dq = dq + N @ dls(JrN) @ (rot_weight * e_rot - Jr @ dq)
                N = N @ (np.eye(6) - dls(JrN) @ JrN)
            dq = dq + N @ (0.05 * (HOME_Q - q) + self._avoid_head(sd))
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        return q, err

    def link_points(self, data: mujoco.MjData, n: int = 6) -> list[tuple[int, np.ndarray]]:
        """(body_id, point) samples along this arm's capsule links."""
        out = []
        for g in self.geom_ids:
            if self.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                continue
            c, ax = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)[:, 2]
            half = self.model.geom_size[g, 1]
            out += [(self.model.geom_bodyid[g], c + t * ax) for t in np.linspace(-half, half, n)]
        return out

    def _avoid_head(self, sd: mujoco.MjData, margin: float = 0.04, gain: float = 2.0) -> np.ndarray:
        """Joint-space push that moves arm links out of an inflated head volume.
        Applied in the null space of the tool task, so it never moves the tip."""
        dq = np.zeros(6)
        if self.head is None:
            return dq
        pts = self.link_points(sd)
        P = np.array([p for _, p in pts])
        d = self.head.approx_distance(P)
        close = np.nonzero(d < margin)[0]
        if len(close) == 0:
            return dq
        normals = self.head.normal(P[close] - self.head.center)
        jacp = np.zeros((3, self.model.nv))
        for k, n in zip(close, normals):
            mujoco.mj_jac(self.model, sd, jacp, None, P[k], pts[k][0])
            dq += gain * (margin - d[k]) * (jacp[:, self.dof_adr].T @ n)
        return dq
