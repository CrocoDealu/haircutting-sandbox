"""Safety monitor: keep-out zones, skin clearance, arm/head and arm/arm contact."""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .head import Head
from .robot import Robot


@dataclass
class SafetyEvent:
    step: int
    robot: int
    kind: str          # keep_out:<zone> | skin_contact | arm_head | robot_robot
    detail: float = 0.0


@dataclass
class SafetyMonitor:
    head: Head
    events: list[SafetyEvent] = field(default_factory=list)

    def check(self, step: int, model: mujoco.MjModel, data: mujoco.MjData, robots: list[Robot]) -> list[SafetyEvent]:
        new: list[SafetyEvent] = []
        zones = self.head.keep_out_zones()
        for r in robots:
            tip = r.tool_pos(data)
            for z in zones:
                d = np.linalg.norm(tip - z.center)
                if d < z.radius + r.tool.cut_radius:
                    new.append(SafetyEvent(step, r.idx, f"keep_out:{z.name}", float(d)))
            clearance = r.tool.clearance(float(self.head.approx_distance(tip)))
            if clearance < r.tool.skin_clearance:
                new.append(SafetyEvent(step, r.idx, "skin_contact", clearance))
            # arm links (not the tool tip) entering the head volume
            pts = np.array([p for _, p in r.link_points(data)])
            if len(pts) and (self.head.scaled_radius(pts) < 1.0).any():
                new.append(SafetyEvent(step, r.idx, "arm_head"))
        # robot-robot contacts come straight from MuJoCo's collision detection
        owner = {g: r.idx for r in robots for g in r.geom_ids}
        for c in data.contact[: data.ncon]:
            a, b = owner.get(c.geom1), owner.get(c.geom2)
            if a is not None and b is not None and a != b:
                new.append(SafetyEvent(step, a, "robot_robot", float(c.dist)))
        self.events.extend(new)
        return new

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.events:
            out[e.kind] = out.get(e.kind, 0) + 1
        return out
