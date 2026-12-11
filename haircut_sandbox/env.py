"""HaircutSandbox: the environment agents (scripted, learned or LLM-driven) talk to.

One ``step()`` = one control tick (default 20 ms of physics). Each robot gets an
optional ``ToolCommand``; the sandbox solves IK, runs MuJoCo physics, cuts hair
along the *actually executed* tool path, and checks safety. The interface is a
plain dict API so it can later be wrapped as a Gymnasium / PettingZoo env or
exposed as tools to a planner model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .hair import Hair, HairConfig
from .head import Head
from .metrics import length_error, region_report
from .robot import Robot
from .safety import SafetyMonitor
from .scene import HOME_Q, RobotMount, build_mjcf, default_mounts
from .tools import CLIPPER, CuttingTool


@dataclass
class ToolCommand:
    target: np.ndarray          # desired tool-tip position (world, m)
    cutting: bool = True        # clipper on/off, or scissors closed this step
    max_speed: float = 0.25     # m/s cap on commanded tip motion
    approach: np.ndarray | None = None  # optional unit vector: tool axis, pointing at the skin


@dataclass
class SandboxConfig:
    n_robots: int = 1
    tools: list[CuttingTool] | None = None     # one per robot; default all clippers
    mounts: list[RobotMount] | None = None
    hair: HairConfig = field(default_factory=HairConfig)
    control_dt: float = 0.02
    halt_on_violation: bool = False            # True = e-stop the offending robot


class HaircutSandbox:
    def __init__(self, cfg: SandboxConfig | None = None):
        self.cfg = cfg or SandboxConfig()
        self.head = Head()
        mounts = self.cfg.mounts or default_mounts(self.cfg.n_robots)
        tools = self.cfg.tools or [CLIPPER] * len(mounts)
        self.xml = build_mjcf(self.head, mounts)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.robots = [Robot(self.model, i, tools[i], self.head) for i in range(len(mounts))]
        self.n_substeps = max(1, round(self.cfg.control_dt / self.model.opt.timestep))
        self.reset()

    # ------------------------------------------------------------------ api
    def reset(self, seed: int | None = None) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        for r in self.robots:
            self.data.qpos[r.qpos_adr] = HOME_Q
            self.data.ctrl[r.act_ids] = HOME_Q
        mujoco.mj_forward(self.model, self.data)
        hcfg = self.cfg.hair if seed is None else HairConfig(**{**self.cfg.hair.__dict__, "seed": seed})
        self.hair = Hair(self.head, hcfg)
        self.safety = SafetyMonitor(self.head)
        self.step_count = 0
        self.halted = [False] * len(self.robots)
        self._cmd_pos = [r.tool_pos(self.data) for r in self.robots]
        return self.observe()

    def step(self, commands: dict[int, ToolCommand]) -> dict:
        dt = self.cfg.control_dt
        # 1. turn tool targets into joint targets (rate-limited, per robot)
        for r in self.robots:
            cmd = commands.get(r.idx)
            if cmd is None or self.halted[r.idx]:
                continue
            delta = np.asarray(cmd.target, float) - self._cmd_pos[r.idx]
            dist = np.linalg.norm(delta)
            lim = cmd.max_speed * dt
            if dist > lim:
                delta *= lim / dist
            self._cmd_pos[r.idx] = self._cmd_pos[r.idx] + delta
            q, _ = r.solve_ik(self.data, self._cmd_pos[r.idx], cmd.approach)
            self.data.ctrl[r.act_ids] = q
        # 2. physics, recording the real tool path
        prev = [r.tool_pos(self.data) for r in self.robots]
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        # 3. cut along the swept tool volume
        cuts = {}
        for r in self.robots:
            cmd = commands.get(r.idx)
            active = cmd is not None and cmd.cutting and not self.halted[r.idx]
            if not active:
                cuts[r.idx] = 0
                continue
            cut = self.hair.cut_with_guard if r.tool.kind == "clipper" else self.hair.cut_with_capsule
            cuts[r.idx] = cut(prev[r.idx], r.tool_pos(self.data), r.tool.cut_radius, r.idx)
        # 4. safety
        self.step_count += 1
        events = self.safety.check(self.step_count, self.model, self.data, self.robots)
        if self.cfg.halt_on_violation:
            for e in events:
                self.halted[e.robot] = True
        obs = self.observe()
        obs["cuts"] = cuts
        obs["safety_events"] = [e.__dict__ for e in events]
        return obs

    def observe(self) -> dict:
        return {
            "step": self.step_count,
            "time": self.data.time,
            "tool_pos": {r.idx: r.tool_pos(self.data) for r in self.robots},
            "regions": region_report(self.hair),
            "halted": list(self.halted),
        }

    def evaluate(self, target: dict[str, float]) -> dict:
        return {**length_error(self.hair, target), "safety": self.safety.summary(),
                "steps": self.step_count, "sim_time_s": round(self.data.time, 3)}

    # ------------------------------------------------------------------ helpers
    def scalp_point(self, u_local: np.ndarray, offset: float) -> np.ndarray:
        """Point at ``offset`` metres outside the scalp, along the normal at unit
        direction ``u_local`` (head frame). Handy for writing planners."""
        u = np.asarray(u_local, float)
        u = u / np.linalg.norm(u)
        p = u * self.head.axes
        return self.head.center + p + offset * self.head.normal(p)
