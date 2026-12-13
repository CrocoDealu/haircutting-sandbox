"""Starting-hairstyle generator.

The thesis task is *one* target haircut produced from *many* starting styles.
A ``Style`` describes the client's hair before the cut: length per region,
smooth unevenness, patches (e.g. a botched home cut), combing direction
(how hair leaves the scalp) and stiffness. ``PRESETS`` are named, readable
styles; ``random_style`` samples new ones for training and evaluation sets.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .hair import StrandProps
from .head import REGIONS, HeadBase

COMBS = ("down", "back", "forward", "side_part", "messy")


@dataclass
class Style:
    name: str = "custom"
    base_length: float = 0.08                     # m
    region_scale: dict[str, float] = field(default_factory=dict)  # multiplies base_length per region
    noise_amp: float = 0.0                        # relative smooth unevenness (0.3 = +/-30 %)
    noise_freq: float = 3.0                       # spatial frequency of that unevenness
    patches: int = 0                              # number of shorter patches
    patch_depth: float = 0.5                      # patch length multiplier
    patch_radius: float = 0.35                    # unit-sphere radius of a patch
    length_jitter: float = 0.04                   # relative per-strand noise
    comb: str = "down"                            # one of COMBS
    part_y: float = 0.35                          # side-part position (unit coords, + = left)
    tilt_deg: float = 60.0                        # angle of hair from the scalp normal at the root
    stiffness: float = 0.5                        # 0 = limp, 1 = very stiff
    stiffness_jitter: float = 0.1

    def generate(self, head: HeadBase, roots: np.ndarray, normals: np.ndarray, region: np.ndarray,
                 rng: np.random.Generator) -> StrandProps:
        n = len(roots)
        u = head.unit_dir(roots)
        scale = np.array([self.region_scale.get(r, 1.0) for r in REGIONS])[region]
        L = self.base_length * scale
        if self.noise_amp > 0:
            k = rng.normal(size=(6, 3)) * self.noise_freq
            ph = rng.uniform(0, 2 * np.pi, 6)
            noise = np.sin(u @ k.T + ph).sum(1) / np.sqrt(3)
            L = L * (1 + self.noise_amp * np.clip(noise, -2, 2) / 2)
        for _ in range(self.patches):
            c = u[rng.integers(n)]
            w = np.exp(-np.sum((u - c) ** 2, 1) / (2 * self.patch_radius**2 / 4))
            L = L * (1 - (1 - self.patch_depth) * w)
        L = L * (1 + rng.normal(0, self.length_jitter, n))
        L = np.clip(L, 0.003, 0.16)

        comb = self._comb_dirs(u, rng)
        t = comb - np.sum(comb * normals, 1, keepdims=True) * normals
        tn = np.linalg.norm(t, axis=1, keepdims=True)
        t = np.where(tn > 1e-6, t / np.maximum(tn, 1e-9), 0.0)
        tilt = np.radians(self.tilt_deg + rng.normal(0, 5, n))[:, None]
        fdir = np.cos(tilt) * normals + np.sin(tilt) * t
        stiff = np.clip(self.stiffness + rng.normal(0, self.stiffness_jitter, n), 0.0, 0.95)
        return StrandProps(L, fdir, stiff, {"style": self.name})

    def _comb_dirs(self, u: np.ndarray, rng) -> np.ndarray:
        n = len(u)
        down = np.tile([0.0, 0.0, -1.0], (n, 1))
        if self.comb == "down":
            return down
        if self.comb == "back":
            return np.tile([-1.0, 0.0, -0.4], (n, 1))
        if self.comb == "forward":
            return np.tile([1.0, 0.0, -0.3], (n, 1))
        if self.comb == "side_part":
            side = np.sign(u[:, 1] - self.part_y)[:, None]
            return np.concatenate([np.zeros((n, 1)) - 0.2, side, np.full((n, 1), -0.5)], 1)
        if self.comb == "messy":
            return rng.normal(size=(n, 3))
        raise ValueError(f"unknown comb {self.comb!r}, expected one of {COMBS}")


SHORT_SIDES = {"left_side": 0.25, "right_side": 0.25, "back": 0.3, "nape": 0.2}

PRESETS: dict[str, Style] = {
    "grown_out_buzz": Style("grown_out_buzz", 0.025, stiffness=0.85, tilt_deg=35),
    "short_uniform": Style("short_uniform", 0.05, comb="back", stiffness=0.7),
    "medium_uniform": Style("medium_uniform", 0.08, comb="down", stiffness=0.5),
    "long": Style("long", 0.14, comb="down", stiffness=0.25, tilt_deg=70),
    "grown_out_undercut": Style("grown_out_undercut", 0.10, region_scale=SHORT_SIDES, comb="back", stiffness=0.45),
    "side_part": Style("side_part", 0.07, comb="side_part", stiffness=0.55),
    "fringe_forward": Style("fringe_forward", 0.06, comb="forward", stiffness=0.6),
    "shaggy_uneven": Style("shaggy_uneven", 0.09, noise_amp=0.35, patches=2, patch_depth=0.6, stiffness=0.4),
    "botched_home_cut": Style("botched_home_cut", 0.06, noise_amp=0.25, patches=4, patch_depth=0.35,
                              comb="messy", stiffness=0.6),
}


def random_style(rng: np.random.Generator) -> Style:
    """A random variation of a random preset (lengths, unevenness, comb, stiffness)."""
    base = PRESETS[rng.choice(list(PRESETS))]
    return replace(
        base,
        name=f"{base.name}~rand",
        base_length=float(np.clip(base.base_length * rng.uniform(0.75, 1.3), 0.015, 0.15)),
        noise_amp=float(np.clip(base.noise_amp + rng.uniform(0, 0.2), 0, 0.5)),
        patches=int(base.patches + rng.integers(0, 2)),
        comb=str(rng.choice(COMBS)) if rng.random() < 0.3 else base.comb,
        part_y=float(rng.uniform(-0.5, 0.5)),
        stiffness=float(np.clip(base.stiffness + rng.normal(0, 0.1), 0.1, 0.9)),
    )
