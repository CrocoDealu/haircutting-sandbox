"""Per-region hair length readout and error against a target haircut.

A *target* here is the simplest possible haircut description: a desired length
per scalp region (metres). Later phases can swap in richer targets (a dense
length map over the scalp, a silhouette, an image) as long as they can be
turned into a per-strand target length via ``target_per_strand``.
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
        rep[name] = {
            "n": int(len(L)),
            "mean_mm": float(L.mean() * 1000),
            "std_mm": float(L.std() * 1000),
            "min_mm": float(L.min() * 1000),
            "max_mm": float(L.max() * 1000),
        }
    return rep


def target_per_strand(hair: Hair, target: dict[str, float]) -> np.ndarray:
    """Expand a {region: length_m} target into one target length per strand.
    Regions missing from the target mean 'leave as is'."""
    t = hair.length.copy()
    for i, r in enumerate(REGIONS):
        if r in target:
            t[hair.region == i] = target[r]
    return t


def length_error(hair: Hair, target: dict[str, float]) -> dict[str, float]:
    """Per-region and overall mean absolute error (mm), plus over-cut fraction.

    Over-cut (strand shorter than target by >2 mm) is reported separately
    because it is irreversible, so it should weigh more than under-cut.
    """
    tgt = target_per_strand(hair, target)
    err = hair.length - tgt
    out = {}
    for i, r in enumerate(REGIONS):
        m = hair.region == i
        if r in target and m.any():
            out[f"{r}_mae_mm"] = float(np.abs(err[m]).mean() * 1000)
    out["overall_mae_mm"] = float(np.abs(err).mean() * 1000)
    out["overcut_frac"] = float((err < -0.002).mean())
    out["undercut_frac"] = float((err > 0.002).mean())
    return out
