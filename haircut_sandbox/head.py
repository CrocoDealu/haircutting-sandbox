"""Head model: an ellipsoid with a hairline, scalp regions and keep-out zones.

Frame convention (head frame == world frame translated to the head centre):
  +x = front (face), +y = left, +z = up.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REGIONS = ("fringe", "top", "crown", "left_side", "right_side", "back", "nape")


@dataclass
class KeepOutZone:
    name: str
    center: np.ndarray  # world frame
    radius: float


@dataclass
class Head:
    center: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.5]))
    # semi-axes (front-back, left-right, up-down) in metres; roughly an adult head
    axes: np.ndarray = field(default_factory=lambda: np.array([0.100, 0.078, 0.115]))

    # ------------------------------------------------------------------ geometry
    def normal(self, p_local: np.ndarray) -> np.ndarray:
        """Outward surface normal at local points (N,3) on the ellipsoid."""
        n = p_local / self.axes**2
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def scaled_radius(self, p_world: np.ndarray) -> np.ndarray:
        """Ellipsoid 'radius' (1 on the surface, <1 inside) of world points."""
        q = (np.asarray(p_world) - self.center) / self.axes
        return np.linalg.norm(q, axis=-1)

    def approx_distance(self, p_world: np.ndarray) -> np.ndarray:
        """Cheap signed distance to the scalp (positive outside).

        Exact ellipsoid distance needs an iterative solve; the first-order
        estimate (r-1)/|grad r| is accurate to <1 mm for points close to the
        surface, which is the regime that matters for safety checks.
        """
        p = np.asarray(p_world) - self.center
        q = p / self.axes
        r = np.linalg.norm(q, axis=-1)
        grad = q / self.axes / np.maximum(r, 1e-9)[..., None]
        return (r - 1.0) / np.linalg.norm(grad, axis=-1)

    def push_outside(self, p_world: np.ndarray, margin: float = 0.002) -> np.ndarray:
        """Project points that are inside the (inflated) head back onto its surface."""
        p = np.asarray(p_world) - self.center
        axes = self.axes + margin
        r = np.linalg.norm(p / axes, axis=-1, keepdims=True)
        p = np.where(r < 1.0, p / np.maximum(r, 1e-9), p)
        return p + self.center

    # ------------------------------------------------------------------ scalp
    @staticmethod
    def is_scalp(p_local_unit: np.ndarray) -> np.ndarray:
        """Hairline test on unit-sphere coordinates (x front, y left, z up)."""
        x, y, z = p_local_unit[..., 0], p_local_unit[..., 1], p_local_unit[..., 2]
        face = (x > 0.25) & (z < 0.45)          # forehead hairline
        ears = (np.abs(y) > 0.75) & (z < 0.05) & (x > -0.35)  # around the ears
        low = z < -0.35                          # below the nape
        return ~(face | ears | low)

    @staticmethod
    def region_of(p_local_unit: np.ndarray) -> np.ndarray:
        """Integer region id (index into REGIONS) for unit-sphere scalp points."""
        x, y, z = p_local_unit[..., 0], p_local_unit[..., 1], p_local_unit[..., 2]
        reg = np.full(x.shape, REGIONS.index("top"))
        reg[(x > 0.3) & (z <= 0.85)] = REGIONS.index("fringe")
        reg[(x < -0.3) & (z > 0.55)] = REGIONS.index("crown")
        side = (z <= 0.55) & (np.abs(x) <= 0.55)
        reg[side & (y > 0)] = REGIONS.index("left_side")
        reg[side & (y < 0)] = REGIONS.index("right_side")
        reg[(x < -0.55) & (z <= 0.55)] = REGIONS.index("back")
        reg[(x < -0.2) & (z <= 0.0)] = REGIONS.index("nape")
        return reg

    def sample_scalp(self, n: int, rng: np.random.Generator):
        """Sample ~n hair roots on the scalp. Returns (roots_world, normals, region_ids)."""
        # oversample a jittered Fibonacci sphere, then keep the scalp part
        m = int(n * 2.2)
        i = np.arange(m) + 0.5
        phi = np.arccos(1 - 2 * i / m)
        theta = np.pi * (1 + 5**0.5) * i + rng.uniform(0, 0.05, m)
        u = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], -1)
        u = u[self.is_scalp(u)]
        if len(u) > n:
            u = u[rng.choice(len(u), n, replace=False)]
        local = u * self.axes
        return local + self.center, self.normal(local), self.region_of(u)

    # ------------------------------------------------------------------ safety
    def keep_out_zones(self) -> list[KeepOutZone]:
        a, c = self.axes, self.center
        return [
            KeepOutZone("left_ear", c + np.array([-0.005, a[1], -0.01]), 0.035),
            KeepOutZone("right_ear", c + np.array([-0.005, -a[1], -0.01]), 0.035),
            KeepOutZone("left_eye", c + np.array([a[0] * 0.92, 0.032, 0.005]), 0.025),
            KeepOutZone("right_eye", c + np.array([a[0] * 0.92, -0.032, 0.005]), 0.025),
            KeepOutZone("neck", c + np.array([-0.01, 0.0, -a[2] - 0.05]), 0.07),
        ]
