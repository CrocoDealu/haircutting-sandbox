"""Head models.

``MeshHead`` (default) is a realistic head and neck cropped from the CC0
MakeHuman base mesh, with a precomputed signed-distance field (SDF) for fast
distance / normal / collision queries. ``EllipsoidHead`` is the analytic
stand-in from v1, kept for fast unit tests and ablations.

Both expose the same interface, so the hair, robots, safety monitor and
planners never care which one is used.

Frame: +x front (face), +y left, +z up, metres.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .backend import to_numpy, xp_of

REGIONS = ("fringe", "top", "crown", "left_side", "right_side", "back", "nape")
ASSETS = Path(__file__).parent / "assets"


@dataclass
class KeepOutZone:
    name: str
    center: np.ndarray  # world frame
    radius: float


class HeadBase:
    center: np.ndarray   # skull centre, world frame
    axes: np.ndarray     # approximate skull semi-axes, used to map points to "unit-sphere" coordinates

    # ---- geometry, implemented by subclasses (accept NumPy or CuPy arrays) ----
    def sdf(self, P):
        raise NotImplementedError

    def normal_at(self, P):
        raise NotImplementedError

    def _sample_surface(self, m: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def sdf_and_normal(self, P):
        return self.sdf(P), self.normal_at(P)

    # ---- shared helpers ----
    def approx_distance(self, P):
        """Signed distance to the skin (positive outside). Alias kept from v1."""
        return self.sdf(P)

    def project(self, P, iters: int = 3):
        """Closest point on the skin."""
        xp = xp_of(P)
        P = xp.asarray(P, dtype=float)
        for _ in range(iters):
            P = P - self.sdf(P)[..., None] * self.normal_at(P)
        return P

    def push_outside(self, P, margin: float = 0.002):
        """Move points closer than ``margin`` to the skin back out along the normal."""
        xp = xp_of(P)
        d = self.sdf(P)
        push = xp.maximum(margin - d, 0.0)
        return P + push[..., None] * self.normal_at(P)

    def inside(self, P) -> np.ndarray:
        return to_numpy(self.sdf(P)) < 0

    def unit_dir(self, P) -> np.ndarray:
        q = (np.asarray(P) - self.center) / self.axes
        return q / np.linalg.norm(q, axis=-1, keepdims=True)

    @staticmethod
    def is_scalp(u: np.ndarray) -> np.ndarray:
        """Hairline test on unit-sphere coordinates (x front, y left, z up)."""
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
        face = (x > 0.25) & (z < 0.45)                          # forehead hairline
        ears = (np.abs(y) > 0.75) & (z < 0.05) & (x > -0.35)    # around the ears
        low = z < -0.35                                          # below the nape
        return ~(face | ears | low)

    @staticmethod
    def region_of(u: np.ndarray) -> np.ndarray:
        x, y, z = u[..., 0], u[..., 1], u[..., 2]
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
        """~n hair roots on the scalp: (roots, outward normals, region ids)."""
        P, N = self._sample_surface(int(n * 4), rng)
        u = self.unit_dir(P)
        keep = self.is_scalp(u)
        P, N, u = P[keep], N[keep], u[keep]
        if len(P) > n:
            idx = rng.choice(len(P), n, replace=False)
            P, N, u = P[idx], N[idx], u[idx]
        return P, N, self.region_of(u)

    def surface_point(self, u_local, offset: float = 0.0) -> np.ndarray:
        """Skin point hit by a ray from the skull centre along unit direction
        ``u_local`` (unit-sphere coordinates), plus ``offset`` along the normal."""
        u = np.asarray(u_local, float)
        d = u * self.axes
        d = d / np.linalg.norm(d)
        lo, hi = 0.0, 0.3
        for _ in range(40):  # bisection on the ray for sdf == 0 (outermost crossing from outside)
            mid = 0.5 * (lo + hi)
            if float(self.sdf(self.center + mid * d)) < 0:
                lo = mid
            else:
                hi = mid
        p = self.center + hi * d
        return p + offset * self.normal_at(p[None])[0]

    def keep_out_zones(self) -> list[KeepOutZone]:
        raise NotImplementedError

    def mjcf(self) -> tuple[str, str, dict[str, bytes]]:
        """(asset xml, geom xml, asset files) to put the head in a MuJoCo scene."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
class EllipsoidHead(HeadBase):
    def __init__(self, center=(0.0, 0.0, 0.5), axes=(0.100, 0.078, 0.115)):
        self.center = np.array(center, float)
        self.axes = np.array(axes, float)

    def sdf(self, P):
        xp = xp_of(P)
        c, a = xp.asarray(self.center), xp.asarray(self.axes)
        q = (xp.asarray(P) - c) / a
        r = xp.linalg.norm(q, axis=-1)
        grad = q / a / xp.maximum(r, 1e-9)[..., None]
        return (r - 1.0) / xp.linalg.norm(grad, axis=-1)

    def normal_at(self, P):
        xp = xp_of(P)
        c, a = xp.asarray(self.center), xp.asarray(self.axes)
        n = (xp.asarray(P) - c) / a**2
        return n / xp.maximum(xp.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

    def _sample_surface(self, m, rng):
        i = np.arange(m) + 0.5
        phi = np.arccos(1 - 2 * i / m)
        theta = np.pi * (1 + 5**0.5) * i + rng.uniform(0, 0.05, m)
        u = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], -1)
        P = self.center + u * self.axes
        return P, self.normal_at(P)

    def keep_out_zones(self):
        a, c = self.axes, self.center
        return [
            KeepOutZone("left_ear", c + np.array([-0.005, a[1], -0.01]), 0.035),
            KeepOutZone("right_ear", c + np.array([-0.005, -a[1], -0.01]), 0.035),
            KeepOutZone("left_eye", c + np.array([a[0] * 0.92, 0.032, 0.005]), 0.025),
            KeepOutZone("right_eye", c + np.array([a[0] * 0.92, -0.032, 0.005]), 0.025),
            KeepOutZone("neck", c + np.array([-0.01, 0.0, -a[2] - 0.05]), 0.07),
        ]

    def mjcf(self):
        hc = " ".join(f"{v:.4f}" for v in self.center)
        ha = " ".join(f"{v:.4f}" for v in self.axes)
        geom = (f'<geom name="head" type="ellipsoid" pos="{hc}" size="{ha}" rgba="0.95 0.8 0.7 1" '
                f'contype="0" conaffinity="0"/>')
        return "", geom, {}


# ---------------------------------------------------------------------------
def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.array(V), np.array(F)


class MeshHead(HeadBase):
    """Realistic head (MakeHuman CC0 mesh) with an SDF grid for queries."""

    # landmarks in the mesh's own frame (origin = skull centre), measured from the mesh
    EYES = np.array([[0.0615, 0.0308, -0.0066], [0.0615, -0.0308, -0.0066]])
    EARS = np.array([[-0.025, 0.088, -0.011], [-0.025, -0.088, -0.011]])

    def __init__(self, center=(0.0, 0.0, 0.5), mesh: str | Path = ASSETS / "head.obj",
                 sdf_resolution: float = 0.004, sdf_margin: float = 0.13):
        self.center = np.array(center, float)
        self.axes = np.array([0.102, 0.088, 0.115])
        self.mesh_path = Path(mesh)
        V, self.faces = load_obj(self.mesh_path)
        self.vertices = V + self.center
        self._build_sdf(sdf_resolution, sdf_margin)
        self._grid_cache = {}

    # ---- SDF grid ----
    def _build_sdf(self, res: float, margin: float):
        lo = self.vertices.min(0) - margin
        hi = self.vertices.max(0) + margin
        shape = np.ceil((hi - lo) / res).astype(int) + 1
        key = hashlib.sha1(self.mesh_path.read_bytes() + np.array([res, margin, *self.center]).tobytes()).hexdigest()[:16]
        cache_dir = Path(os.environ.get("HAIRCUT_SANDBOX_CACHE", Path.home() / ".cache" / "haircut_sandbox"))
        cache = cache_dir / f"sdf_{key}.npz"
        if cache.exists():
            grid = np.load(cache)["grid"]
        else:
            from scipy.spatial import cKDTree
            S, N = self._sample_surface(400_000, np.random.default_rng(0))
            tree = cKDTree(S)
            axes = [lo[i] + res * np.arange(shape[i]) for i in range(3)]
            G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            dist, idx = tree.query(G, workers=-1)
            sign = np.sign(np.einsum("ij,ij->i", G - S[idx], N[idx]))
            sign[sign == 0] = 1
            grid = (dist * sign).reshape(shape).astype(np.float32)
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, grid=grid)
        self.grid, self.grid_lo, self.grid_res = grid, lo, res
        # channels: sdf, d/dx, d/dy, d/dz (central differences) -> one gather gives value + normal
        gx, gy, gz = np.gradient(grid, res)
        self.grid4 = np.ascontiguousarray(np.stack([grid, gx, gy, gz], -1).astype(np.float32))

    def _grid(self, xp):
        if xp not in self._grid_cache:
            self._grid_cache[xp] = (xp.asarray(self.grid4), xp.asarray(self.grid_lo))
        return self._grid_cache[xp]

    def sdf_and_normal(self, P):
        """Trilinear lookup of distance and gradient in one pass.
        Outside the grid, distance grows with the distance from the grid."""
        xp = xp_of(P)
        grid, lo = self._grid(xp)
        P = xp.asarray(P, dtype=float)
        shp = P.shape[:-1]
        P = P.reshape(-1, 3)
        f = (P - lo) / self.grid_res
        hi = xp.asarray(grid.shape[:3]) - 1.000001
        fc = xp.clip(f, 0, hi)
        i0 = xp.floor(fc).astype(np.int64)
        t = (fc - i0).astype(np.float32)
        nx, ny, nz = grid.shape[:3]
        flat = grid.reshape(-1, 4)
        base = (i0[:, 0] * ny + i0[:, 1]) * nz + i0[:, 2]
        out = 0
        for dx in (0, 1):
            wx = t[:, 0] if dx else 1 - t[:, 0]
            for dy in (0, 1):
                wy = t[:, 1] if dy else 1 - t[:, 1]
                for dz in (0, 1):
                    wz = t[:, 2] if dz else 1 - t[:, 2]
                    out = out + flat[base + (dx * ny + dy) * nz + dz] * (wx * wy * wz)[:, None]
        d = out[:, 0] + xp.linalg.norm((f - fc) * self.grid_res, axis=-1)
        n = out[:, 1:]
        n = n / xp.maximum(xp.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        return d.reshape(shp), n.reshape(shp + (3,))

    def sdf(self, P):
        return self.sdf_and_normal(P)[0]

    def normal_at(self, P):
        return self.sdf_and_normal(P)[1]

    def push_outside(self, P, margin: float = 0.002):
        xp = xp_of(P)
        d, n = self.sdf_and_normal(P)
        return P + xp.maximum(margin - d, 0.0)[..., None] * n

    def _sample_surface(self, m, rng):
        V, F = self.vertices, self.faces
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        cr = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(cr, axis=1)
        fi = rng.choice(len(F), m, p=area / area.sum())
        r1, r2 = rng.random(m), rng.random(m)
        s = np.sqrt(r1)
        P = (1 - s)[:, None] * a[fi] + (s * (1 - r2))[:, None] * b[fi] + (s * r2)[:, None] * c[fi]
        N = cr[fi] / np.linalg.norm(cr[fi], axis=1, keepdims=True)
        return P, N

    def keep_out_zones(self):
        c = self.center
        return [
            KeepOutZone("left_ear", c + self.EARS[0] + [0, -0.01, 0], 0.035),
            KeepOutZone("right_ear", c + self.EARS[1] + [0, 0.01, 0], 0.035),
            KeepOutZone("left_eye", c + self.EYES[0] + [0.03, 0, 0], 0.025),
            KeepOutZone("right_eye", c + self.EYES[1] + [0.03, 0, 0], 0.025),
            KeepOutZone("neck", c + np.array([0.0, 0.0, -0.16]), 0.07),
        ]

    def mjcf(self):
        hc = " ".join(f"{v:.4f}" for v in self.center)
        asset = '<mesh name="head_mesh" file="head.obj"/>'
        geom = (f'<geom name="head" type="mesh" mesh="head_mesh" pos="{hc}" rgba="0.95 0.8 0.7 1" '
                f'contype="0" conaffinity="0"/>')
        return asset, geom, {"head.obj": self.mesh_path.read_bytes()}


Head = MeshHead  # default
