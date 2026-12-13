"""Per-region hair length readout and error against a target haircut.

A target is either a ``{region: length_m}`` dict (v1) or a callable that maps
unit-sphere scalp directions to lengths (see ``targets.py``).
"""
from __future__ import annotations

import numpy as np

from .hair import Hair
from .head import REGIONS


def region_report(hair: Hair) -> dict[str, dict[str, float]]:
    rep = {}
    for name, L in hair.region_lengths().items():
        if len(L) == 0:
            continue
        rep[name] = {"n": int(len(L)), "mean_mm": float(L.mean() * 1000), "std_mm": float(L.std() * 1000),
                     "min_mm": float(L.min() * 1000), "max_mm": float(L.max() * 1000)}
    return rep


def target_per_strand(hair: Hair, target) -> np.ndarray:
    if callable(target):
        return np.asarray(target(hair.head.unit_dir(hair.roots_np)), float)
    t = hair.lengths().copy()
    for i, r in enumerate(REGIONS):
        if r in target:
            t[hair.region == i] = target[r]
    return t


def length_error(hair: Hair, target, tol: float = 0.002) -> dict[str, float]:
    """Mean absolute error (mm) overall and per region, plus:

    * ``feasible_mae_mm``: error over strands that started at least as long as
      their target (you cannot cut hair longer), the fair score to compare planners,
    * ``infeasible_frac``: strands that started too short for the target,
    * ``overcut_frac`` / ``undercut_frac``: strands more than ``tol`` too short / too long.
      Over-cut is irreversible, so it should weigh more than under-cut.
    """
    L = hair.lengths()
    tgt = target_per_strand(hair, target)
    feasible = hair.rest_length >= tgt - 1e-3
    err = L - np.minimum(tgt, hair.rest_length)   # best achievable is min(start, target)
    out = {}
    for i, r in enumerate(REGIONS):
        m = hair.region == i
        if m.any():
            out[f"{r}_mae_mm"] = float(np.abs(err[m]).mean() * 1000)
    out["overall_mae_mm"] = float(np.abs(err).mean() * 1000)
    out["feasible_mae_mm"] = float(np.abs(err[feasible]).mean() * 1000) if feasible.any() else float("nan")
    out["infeasible_frac"] = float((~feasible).mean())
    out["overcut_frac"] = float((err < -tol).mean())
    out["undercut_frac"] = float((err > tol).mean())
    return out
