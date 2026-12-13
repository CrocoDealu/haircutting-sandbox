"""Target haircuts: a desired length for every point of the scalp.

The thesis fixes one target, ``CLASSIC_TAPER`` (short back and sides blending
into a longer top), and varies the starting style. A target is any callable
mapping unit-sphere scalp directions (N,3) to lengths (N,) in metres, so
richer targets (from images, text, barbers' specs) can be added later.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def smoothstep(a: float, b: float, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


@dataclass
class TaperTarget:
    name: str = "classic_taper"
    nape: float = 0.006        # m at the very bottom of the neckline
    sides: float = 0.012       # m on the sides and back
    top: float = 0.035         # m on top
    fringe: float = 0.045      # m at the front of the top
    blend_lo: float = 0.30     # unit height where the taper into the top starts
    blend_hi: float = 0.65     # ...and ends

    def __call__(self, u: np.ndarray) -> np.ndarray:
        x, z = u[:, 0], u[:, 2]
        side = self.nape + (self.sides - self.nape) * smoothstep(-0.35, 0.0, z)
        top = self.top + (self.fringe - self.top) * smoothstep(0.1, 0.6, x)
        return side + (top - side) * smoothstep(self.blend_lo, self.blend_hi, z)

    def describe(self) -> str:
        return (f"{self.name}: nape {self.nape * 1000:.0f} mm, sides/back {self.sides * 1000:.0f} mm, "
                f"top {self.top * 1000:.0f} mm, fringe {self.fringe * 1000:.0f} mm")


CLASSIC_TAPER = TaperTarget()
