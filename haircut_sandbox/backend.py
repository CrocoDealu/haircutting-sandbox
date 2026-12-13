"""Array backend: NumPy on CPU (default), CuPy on NVIDIA GPUs (optional).

Hair physics and cutting are written against the NumPy API only, so the same
code runs on CuPy by passing ``backend="cupy"``. Everything that talks to
MuJoCo or reports metrics converts back with ``to_numpy``.
"""
from __future__ import annotations

import numpy as np

try:  # optional
    import cupy as _cp  # type: ignore
except Exception:  # pragma: no cover - cupy is not installed on most machines
    _cp = None


def get_xp(backend: str = "numpy"):
    if backend == "numpy":
        return np
    if backend == "cupy":
        if _cp is None:
            raise ImportError("backend='cupy' needs CuPy: pip install cupy-cuda12x (NVIDIA GPU only)")
        return _cp
    raise ValueError(f"unknown backend {backend!r}")


def xp_of(a):
    if _cp is not None and isinstance(a, _cp.ndarray):
        return _cp
    return np


def to_numpy(a) -> np.ndarray:
    if _cp is not None and isinstance(a, _cp.ndarray):
        return _cp.asnumpy(a)
    return np.asarray(a)
