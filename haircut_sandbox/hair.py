"""Strand hair with position-based dynamics (position-based, follow-the-leader) and cutting.

Each strand is a chain of up to ``max_segments`` segments of ``segment_length``
(the tip segment can be shorter). Per substep the solver applies gravity and
damping (Verlet), then iterates:

damping (Verlet), then makes one Follow-The-Leader pass from root to tip:

* stretch: each segment keeps exactly its rest length (inextensible hair),
* bending: each segment's direction is blended towards its parent's with a
  per-strand stiffness (stiff short hair vs. soft long hair),
* root: node 0 is pinned to the follicle and the first segment follows the
  follicle direction, so hair leaves the scalp at a realistic angle,
* collision: nodes are pushed out of the head using its signed-distance field.

The pass is vectorised over all strands (NumPy on CPU, CuPy on an NVIDIA GPU
with ``backend="cupy"``). No strand-strand collisions yet.

Cutting a strand means shortening it: nodes past the cut collapse onto the new
tip and the solver ignores them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backend import get_xp, to_numpy
from .head import REGIONS, HeadBase


@dataclass
class HairConfig:
    n_strands: int = 2500
    segment_length: float = 0.005    # m
    max_length: float = 0.16         # m, longest supported strand
    gravity: float = 9.81
    damping: float = 0.2             # velocity damping per substep (0..1)
    substeps: int = 2
    dt: float = 0.02                 # s per hair step
    collision_margin: float = 0.0015  # m, hair thickness / offset from skin
    settle_steps: int = 40           # steps of free settling after reset
    backend: str = "numpy"           # "numpy" or "cupy"
    seed: int = 0


@dataclass
class StrandProps:
    """Per-strand properties produced by the style generator."""
    length: np.ndarray        # (N,) m
    follicle_dir: np.ndarray  # (N,3) unit vector, direction hair leaves the scalp
    stiffness: np.ndarray     # (N,) bending stiffness in [0,1]
    extra: dict = field(default_factory=dict)


class Hair:
    def __init__(self, head: HeadBase, cfg: HairConfig | None = None, props: StrandProps | None = None,
                 roots=None, normals=None, region=None):
        self.head = head
        self.cfg = cfg or HairConfig()
        self.xp = get_xp(self.cfg.backend)
        rng = np.random.default_rng(self.cfg.seed)
        if roots is None:
            roots, normals, region = head.sample_scalp(self.cfg.n_strands, rng)
        self.roots_np, self.normals_np, self.region = roots, normals, region
        n = len(roots)
        if props is None:
            props = StrandProps(np.full(n, 0.08), normals.copy(), np.full(n, 0.5))
        self.props = props
        self.M = int(np.ceil(self.cfg.max_length / self.cfg.segment_length))
        self.rest_length = np.clip(props.length, 0.0, self.M * self.cfg.segment_length)
        xp = self.xp
        self.roots = xp.asarray(roots)
        self.fdir = xp.asarray(props.follicle_dir / np.linalg.norm(props.follicle_dir, axis=1, keepdims=True))
        self.stiff = xp.asarray(np.clip(props.stiffness, 0, 1))
        self.length = xp.asarray(self.rest_length.copy())
        self._init_positions()
        self.cut_log: list[dict] = []
        for _ in range(self.cfg.settle_steps):
            self.step()

    def __len__(self) -> int:
        return len(self.roots_np)

    # ------------------------------------------------------------------ state
    def _seg_rest(self):
        """(N, M) rest length of each segment given current strand lengths."""
        xp, s = self.xp, self.cfg.segment_length
        k = xp.arange(self.M)[None, :]
        return xp.clip(self.length[:, None] - k * s, 0.0, s)

    def _init_positions(self):
        xp = self.xp
        seg = self._seg_rest()
        S = xp.concatenate([xp.zeros((len(self), 1)), xp.cumsum(seg, axis=1)], axis=1)  # (N, M+1)
        self.X = self.roots[:, None, :] + S[..., None] * self.fdir[:, None, :]
        self.X = self.head.push_outside(self.X.reshape(-1, 3), self.cfg.collision_margin).reshape(self.X.shape)
        self.X_prev = self.X.copy()

    # ------------------------------------------------------------------ physics
    dt_override: float | None = None

    def step(self, n: int = 1):
        dt = self.dt_override or self.cfg.dt
        for _ in range(n):
            for _ in range(self.cfg.substeps):
                self._substep(dt / self.cfg.substeps)

    def _substep(self, dt: float):
        """Verlet prediction, then one Follow-The-Leader pass (Mueller et al. 2012):
        walking root to tip, each node is placed exactly one rest length from its
        parent, along a direction blended between where physics moved it and the
        parent segment's direction (bending stiffness), then pushed out of the
        head. Inextensibility is exact and the pass is O(M) vectorised steps."""
        xp, cfg = self.xp, self.cfg
        rest = self._seg_rest()                                   # (N, M)
        g = xp.asarray([0.0, 0.0, -cfg.gravity])
        pred = self.X + (self.X - self.X_prev) * (1 - cfg.damping) + g * dt * dt
        new = xp.empty_like(pred)
        new[:, 0] = self.roots
        prev_dir = self.fdir
        k = self.stiff[:, None]
        for i in range(1, self.M + 1):
            parent = new[:, i - 1]
            d = pred[:, i] - parent
            d = d / xp.maximum(xp.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
            w = 0.9 if i == 1 else k                              # follicle holds the first segment
            dirn = (1 - w) * d + w * prev_dir
            dirn = dirn / xp.maximum(xp.linalg.norm(dirn, axis=-1, keepdims=True), 1e-12)
            l = rest[:, i - 1:i]
            x = self.head.push_outside(parent + l * dirn, cfg.collision_margin)
            d2 = x - parent
            n2 = xp.linalg.norm(d2, axis=-1, keepdims=True)
            dirn = xp.where(n2 > 1e-9, d2 / xp.maximum(n2, 1e-12), dirn)
            new[:, i] = parent + l * dirn
            prev_dir = dirn
        self.X_prev = self.X
        self.X = new

    def _collapse_inactive(self, X):
        """Nodes beyond each strand's tip sit on the tip."""
        xp = self.xp
        n_active = xp.ceil(self.length / self.cfg.segment_length - 1e-9).astype(int)  # segments in use
        n_active = xp.clip(n_active, 0, self.M)
        tip = X[xp.arange(len(self)), n_active]
        k = xp.arange(self.M + 1)[None, :]
        return xp.where((k > n_active[:, None])[..., None], tip[:, None, :], X)

    # ------------------------------------------------------------------ geometry
    def positions(self):
        """(P, S): node positions (N, M+1, 3) and arc length from the root (N, M+1), as NumPy."""
        xp = self.xp
        S = xp.concatenate([xp.zeros((len(self), 1)), xp.cumsum(self._seg_rest(), axis=1)], axis=1)
        return to_numpy(self.X), to_numpy(S)

    def lengths(self) -> np.ndarray:
        return to_numpy(self.length)

    def tips(self) -> np.ndarray:
        P, S = self.positions()
        n_active = np.clip(np.ceil(self.lengths() / self.cfg.segment_length - 1e-9).astype(int), 0, self.M)
        return P[np.arange(len(self)), n_active]

    # ------------------------------------------------------------------ cutting
    def _apply_cut(self, new_len: np.ndarray, robot_id: int, a, b) -> int:
        cur = self.lengths()
        new_len = np.minimum(cur, new_len)
        changed = new_len < cur - 1e-6
        k = int(changed.sum())
        if k:
            self.length = self.xp.asarray(new_len)
            self.X = self._collapse_inactive(self.X)
            self.X_prev = self._collapse_inactive(self.X_prev)
            self.cut_log.append({"robot": robot_id, "n": k, "a": list(map(float, a)), "b": list(map(float, b))})
        return k

    def cut_with_capsule(self, a, b, radius: float, robot_id: int = -1) -> int:
        """Scissors: cut each strand at the first node (from the root) that lies
        within ``radius`` of the swept blade segment a-b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = self.lengths()
        reach = L + radius + np.linalg.norm(b - a)
        near = np.minimum(np.linalg.norm(self.roots_np - a, axis=1), np.linalg.norm(self.roots_np - b, axis=1)) < reach
        idx = np.nonzero(near & (L > 0))[0]
        if len(idx) == 0:
            return 0
        P, S = self.positions()
        P, S = P[idx], S[idx]
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        inside = np.linalg.norm(P - (a + t[..., None] * ab), axis=-1) < radius
        inside[:, 0] = False  # never cut at the follicle itself
        hit = inside.any(axis=1)
        if not hit.any():
            return 0
        s_cut = S[np.arange(len(idx)), inside.argmax(axis=1)]
        new_len = L.copy()
        new_len[idx[hit]] = s_cut[hit]
        return self._apply_cut(new_len, robot_id, a, b)

    def cut_with_guard(self, a, b, radius: float, robot_id: int = -1) -> int:
        """Clipper with comb guard: the comb lifts and straightens the hair under
        it, so strands rooted within ``radius`` of the point under the blade are
        cut to the blade's height above the skin."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = int(np.ceil(np.linalg.norm(b - a) / (radius / 2))) + 1
        pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
        h = to_numpy(self.head.sdf(pts))
        foot = to_numpy(self.head.project(pts))
        d = np.linalg.norm(self.roots_np[None] - foot[:, None], axis=-1)
        under = (d < radius) & (h[:, None] >= 0)
        if not under.any():
            return 0
        h_cut = np.where(under, h[:, None], np.inf).min(axis=0)
        return self._apply_cut(h_cut, robot_id, a, b)

    # ------------------------------------------------------------------ readout
    def region_lengths(self) -> dict[str, np.ndarray]:
        L = self.lengths()
        return {r: L[self.region == i] for i, r in enumerate(REGIONS)}
