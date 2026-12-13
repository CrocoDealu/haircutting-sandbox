"""Scripted baseline planners.

These are the 'no intelligence' baseline the thesis will compare a planner
model against. They read only the sandbox's public API (head geometry, robot
tool positions) and emit ``ToolCommand``s, exactly as a learned or LLM-driven
planner would.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .env import HaircutSandbox, ToolCommand
from .head import Head

LIFT = 0.07  # m above the scalp when travelling between strokes (clear of hair)


def _unit(az: float, el_z: float) -> np.ndarray:
    """Unit-sphere direction from azimuth (0 = front) and z in [-1, 1]."""
    rxy = np.sqrt(max(0.0, 1 - el_z**2))
    return np.array([rxy * np.cos(az), rxy * np.sin(az), el_z])


def _safe(env: HaircutSandbox, p: np.ndarray, margin: float = 0.006) -> bool:
    return all(np.linalg.norm(p - z.center) > z.radius + margin for z in env.head.keep_out_zones())


def meridian_strokes(env: HaircutSandbox, guard, az_range: tuple[float, float],
                     spacing: float = 0.012, z_lo: float = -0.35, z_hi: float = 0.9,
                     ds: float = 0.006) -> list[tuple[np.ndarray, bool]]:
    """Bottom-to-top clipper strokes (against the grain) over an azimuth sector.

    ``guard`` is a length in metres or a function ``guard(unit_dir) -> m``
    (e.g. a target haircut), so the clipper height follows the target.
    Returns waypoints (position, cutting). Waypoints on bald skin or inside
    keep-out zones are replaced by a lifted, non-cutting waypoint.
    """
    gfun = guard if callable(guard) else (lambda u: guard)
    head: Head = env.head
    equator = np.pi * (head.axes[0] + head.axes[1])       # approx. circumference
    a0, a1 = az_range
    n_strokes = max(1, int(np.ceil((a1 - a0) / (2 * np.pi) * equator / spacing)))
    wps: list[tuple[np.ndarray, bool]] = []
    for k in range(n_strokes):
        az = a0 + (k + 0.5) * (a1 - a0) / n_strokes
        zs = np.arange(z_lo, z_hi, ds / head.axes[2])
        stroke = []
        for z in zs:
            u = _unit(az, z)
            p = env.scalp_point(u, gfun(u))
            ok = Head.is_scalp(u[None])[0] and _safe(env, p)
            stroke.append((p if ok else env.scalp_point(u, LIFT), ok))
        ok_idx = [i for i, (_, c) in enumerate(stroke) if c]
        if not ok_idx:
            continue
        first, last = ok_idx[0], ok_idx[-1]
        # approach from outside, stroke, retreat outside (lifted along the local normal)
        wps.append((env.scalp_point(_unit(az, zs[first]), LIFT), False))
        wps.extend(stroke[first:last + 1])
        wps.append((env.scalp_point(_unit(az, zs[last]), LIFT), False))
    return wps


def top_cap_spiral(env: HaircutSandbox, guard, z_from: float = 0.85,
                   spacing: float = 0.012) -> list[tuple[np.ndarray, bool]]:
    """Concentric rings over the crown/top cap not covered by meridian strokes."""
    gfun = guard if callable(guard) else (lambda u: guard)
    head = env.head
    wps: list[tuple[np.ndarray, bool]] = []
    R = head.axes.mean()
    polar = np.arccos(z_from)
    while polar > 0:
        z = np.cos(polar)
        rxy = np.sin(polar) * head.axes[:2].mean()
        n = max(6, int(2 * np.pi * rxy / 0.006))
        ring = [env.scalp_point(_unit(a, z), gfun(_unit(a, z))) for a in np.linspace(0, 2 * np.pi, n)]
        if not wps:
            wps.append((env.scalp_point(_unit(0, z), LIFT), False))
        wps.extend((p, True) for p in ring)
        polar -= 0.8 * spacing / R
    wps.append((env.scalp_point(np.array([0, 0, 1.0]), gfun(np.array([0, 0, 1.0]))), True))
    wps.append((env.scalp_point(np.array([0, 0, 1.0]), LIFT), False))
    return wps


class BuzzCutPlanner:
    """Clipper cut to ``guard`` (metres, or a per-direction function such as a
    target haircut), split over all robots by sector.

    Robot k gets the azimuth sector facing its base. With several robots the
    sector strokes stop below the top of the head (where all sectors meet) and
    robot 0 does the top cap alone once every other robot has parked: a
    deliberately simple, centralised "mutex" coordination baseline.
    """

    def __init__(self, env: HaircutSandbox, guard=0.012, speed: float = 0.15,
                 tol: float = 0.004, patience: int = 100, orient_tool: bool = False):
        self.env, self.speed, self.tol, self.patience = env, speed, tol, patience
        self.skipped = 0
        self.orient_tool = orient_tool
        n = len(env.robots)
        bases = [env.model.body(f"r{i}_base").pos for i in range(n)]
        if n == 1:
            sectors = [(0.0, 2 * np.pi)]
        else:
            centers = sorted((np.arctan2(b[1], b[0]) % (2 * np.pi), i) for i, b in enumerate(bases))
            sectors = [None] * n
            for (c, i) in centers:
                sectors[i] = (c - np.pi / n, c + np.pi / n)
        z_split = 0.9 if n == 1 else 0.5
        self.queues = [deque(meridian_strokes(env, guard, sec, z_hi=z_split)) for sec in sectors]
        self.cap = deque(top_cap_spiral(env, guard, z_from=z_split - 0.05))
        if n == 1:
            self.queues[0].extend(self.cap)
            self.cap = deque()
        self.home = [env.robots[i].tool_pos(env.data) for i in range(n)]

    @property
    def done(self) -> bool:
        return all(len(q) == 0 for q in self.queues) and not self.cap

    def _parked(self, obs, i) -> bool:
        return not self.queues[i] and np.linalg.norm(obs["tool_pos"][i] - self.home[i]) < 0.03

    def act(self, obs: dict) -> dict[int, ToolCommand]:
        cmds = {}
        # release the top cap to robot 0 once all others are parked
        if self.cap and not self.queues[0] and all(self._parked(obs, i) for i in range(1, len(self.queues))):
            self.queues[0].extend(self.cap)
            self.cap.clear()
        if not hasattr(self, "_wait"):
            self._wait = [0] * len(self.queues)
        for i, q in enumerate(self.queues):
            tip = obs["tool_pos"][i]
            self._wait[i] += 1
            # pop reached waypoints; give up on unreachable ones after `patience` steps
            while q and (np.linalg.norm(q[0][0] - tip) < self.tol or self._wait[i] > self.patience):
                if self._wait[i] > self.patience:
                    self.skipped += 1
                q.popleft()
                self._wait[i] = 0
            if q:
                target, cutting = q[0]
            else:
                target, cutting = self.home[i], False   # park when finished
            # point the clipper at the skin: approach = inward scalp normal at the target
            approach = -self.env.head.normal_at(target[None])[0] if self.orient_tool else None
            cmds[i] = ToolCommand(target=target, cutting=cutting, max_speed=self.speed, approach=approach)
        return cmds


def dilated_guard(target, radius_unit: float = 0.08, n: int = 12):
    """Guard height = max of the target within the clipper footprint.

    The clipper cuts every strand under its ~1 cm footprint to its own height,
    so holding it at the target of the centre point over-cuts strands next to
    it wherever the target rises (the taper). Holding it at the local maximum
    (a morphological dilation) means no strand is ever cut below its target;
    the min over overlapping passes then lands on the target itself."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)

    def g(u):
        u = np.asarray(u, float)
        u = u / np.linalg.norm(u)
        a = np.cross(u, [0.0, 0.0, 1.0])
        if np.linalg.norm(a) < 1e-6:
            a = np.array([1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(u, a)
        ring = u + radius_unit * (np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b)
        pts = np.vstack([u, ring / np.linalg.norm(ring, axis=1, keepdims=True)])
        return float(np.max(target(pts)))
    return g


class TargetHaircutPlanner(BuzzCutPlanner):
    """Scripted baseline for an arbitrary target haircut: the same strokes as
    the buzz cut, with the clipper held at the (dilated) target length for
    every point (clipper-over-comb). Knows nothing about the starting style."""

    def __init__(self, env: HaircutSandbox, target=None, **kw):
        target = env.cfg.target if target is None else target
        if not callable(target):
            raise TypeError("TargetHaircutPlanner needs a callable target (see targets.py)")
        super().__init__(env, guard=dilated_guard(target), **kw)
