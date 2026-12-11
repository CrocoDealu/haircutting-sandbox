"""Strand-based cuttable hair.

Each strand is a root on the scalp plus a rest-shape curve parameterised by
arc length s. The curve leaves the scalp along the normal and bends towards a
"combing" direction (gravity plus a little styling) as s grows. A strand's
current length L truncates that curve, so cutting is simply ``L = min(L, s_cut)``
and the rest of the strand keeps its shape. This is deliberately kinematic
(no dynamics) so it is fast, deterministic and easy to reason about; a
Cosserat-rod or position-based-dynamics strand can replace ``positions()``
later without touching the rest of the sandbox.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .head import REGIONS, Head


@dataclass
class HairConfig:
    n_strands: int = 3000
    initial_length: float = 0.08     # metres
    length_jitter: float = 0.005     # std-dev of natural length variation
    droop: float = 35.0              # how fast strands bend towards the comb direction (1/m)
    n_nodes: int = 24                # polyline resolution per strand
    seed: int = 0


class Hair:
    def __init__(self, head: Head, cfg: HairConfig | None = None):
        self.head = head
        self.cfg = cfg or HairConfig()
        rng = np.random.default_rng(self.cfg.seed)
        self.roots, self.normals, self.region = head.sample_scalp(self.cfg.n_strands, rng)
        n = len(self.roots)
        self.rest_length = np.clip(
            self.cfg.initial_length + rng.normal(0, self.cfg.length_jitter, n), 0.005, None
        )
        self.length = self.rest_length.copy()
        # comb direction: down, slightly backwards (hair falls back and down)
        comb = np.array([-0.25, 0.0, -1.0])
        self.comb = np.broadcast_to(comb / np.linalg.norm(comb), (n, 3)).copy()
        # unit arc-length samples in [0,1]; scaled per strand by its current length
        self._t = np.linspace(0.0, 1.0, self.cfg.n_nodes)
        self.cut_log: list[dict] = []

    def __len__(self) -> int:
        return len(self.roots)

    # ------------------------------------------------------------------ shape
    def positions(self, lengths: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Polyline nodes of every strand.

        Returns (P, S): P is (N, K, 3) world positions, S is (N, K) arc length of
        each node from the root.
        """
        L = self.length if lengths is None else lengths
        S = L[:, None] * self._t[None, :]                      # (N,K)
        w = 1.0 - np.exp(-self.cfg.droop * S)                   # 0 at root -> 1 far out
        d = (1 - w)[..., None] * self.normals[:, None] + w[..., None] * self.comb[:, None]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        ds = np.diff(S, axis=1, prepend=0.0)[..., None]
        P = self.roots[:, None] + np.cumsum(d * ds, axis=1)
        P = self.head.push_outside(P.reshape(-1, 3)).reshape(P.shape)  # no strand through skull
        return P, S

    def tips(self) -> np.ndarray:
        P, _ = self.positions()
        return P[:, -1]

    # ------------------------------------------------------------------ cutting
    def cut_with_capsule(self, a: np.ndarray, b: np.ndarray, radius: float, robot_id: int = -1) -> int:
        """Cut every strand that passes within ``radius`` of segment a-b.

        A clipper sweeping from a to b over one control step is exactly such a
        capsule, which also prevents fast tools from tunnelling through hair.
        Each affected strand is cut at the first node (from the root) inside the
        capsule. Returns the number of strands cut.
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        # broad phase: strands whose root is out of reach can't be touched
        reach = self.length + radius + np.linalg.norm(b - a)
        near = np.minimum(
            np.linalg.norm(self.roots - a, axis=1), np.linalg.norm(self.roots - b, axis=1)
        ) < reach
        idx = np.nonzero(near & (self.length > 0))[0]
        if len(idx) == 0:
            return 0
        P, S = self.positions()
        P, S = P[idx], S[idx]
        ab = b - a
        denom = max(float(ab @ ab), 1e-12)
        t = np.clip(((P - a) @ ab) / denom, 0.0, 1.0)
        dist = np.linalg.norm(P - (a + t[..., None] * ab), axis=-1)
        inside = dist < radius
        hit = inside.any(axis=1)
        if not hit.any():
            return 0
        first = inside.argmax(axis=1)
        s_cut = S[np.arange(len(idx)), first]
        new_len = np.where(hit, np.minimum(self.length[idx], s_cut), self.length[idx])
        changed = new_len < self.length[idx] - 1e-6
        self.length[idx] = new_len
        n = int(changed.sum())
        if n:
            self.cut_log.append({"robot": robot_id, "n": n, "a": a.tolist(), "b": b.tolist()})
        return n

    def cut_with_guard(self, a: np.ndarray, b: np.ndarray, radius: float, robot_id: int = -1) -> int:
        """Clipper-with-comb-guard model.

        A real clipper's comb lifts and straightens the hair under it, so every
        strand rooted under the blade footprint ends up as long as the blade's
        height above the skin. We sample the tool path a->b, project each
        sample to the scalp, and set ``L = min(L, height)`` for strands rooted
        within ``radius`` of that foot point. The agent therefore controls the
        resulting length through how far from the skin it holds the clipper.
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = int(np.ceil(np.linalg.norm(b - a) / (radius / 2))) + 1
        pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
        h = self.head.approx_distance(pts)                         # (n,)
        q = pts - self.head.center
        foot = self.head.center + q / self.head.scaled_radius(pts)[:, None]
        d = np.linalg.norm(self.roots[None] - foot[:, None], axis=-1)   # (n,N)
        under = (d < radius) & (h[:, None] >= 0)
        if not under.any():
            return 0
        h_cut = np.where(under, h[:, None], np.inf).min(axis=0)     # (N,)
        new_len = np.minimum(self.length, h_cut)
        changed = new_len < self.length - 1e-6
        self.length = new_len
        k = int(changed.sum())
        if k:
            self.cut_log.append({"robot": robot_id, "n": k, "a": a.tolist(), "b": b.tolist()})
        return k

    # ------------------------------------------------------------------ readout
    def region_lengths(self) -> dict[str, np.ndarray]:
        return {r: self.length[self.region == i] for i, r in enumerate(REGIONS)}
