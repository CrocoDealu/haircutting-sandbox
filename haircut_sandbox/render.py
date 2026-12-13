"""Quick-look rendering with matplotlib (works headless, no OpenGL needed)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .head import REGIONS


def length_map(env, ax=None, vmax_mm: float | None = None, title: str = ""):
    """2D scalp map: azimuth (0 = front) vs height, each dot a strand coloured by length."""
    hair = env.hair
    u = env.head.unit_dir(hair.roots_np)
    az = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
    ax = ax or plt.gca()
    sc = ax.scatter(az, u[:, 2], c=hair.lengths() * 1000, s=6, cmap="viridis", vmin=0,
                    vmax=vmax_mm or hair.rest_length.max() * 1000)
    ax.set_xlabel("azimuth (deg, 0 = front, +90 = left)")
    ax.set_ylabel("height on head (unit)")
    ax.set_title(title or "strand length (mm)")
    plt.colorbar(sc, ax=ax, label="mm")
    return ax


def scene_3d(env, ax=None, every: int = 2, title: str = ""):
    """3D view of head, hair polylines and robot tool tips."""
    ax = ax or plt.figure().add_subplot(projection="3d")
    c, a = env.head.center, env.head.axes
    if hasattr(env.head, "vertices"):
        V, F = env.head.vertices, env.head.faces
        ax.plot_trisurf(V[:, 0], V[:, 1], V[:, 2], triangles=F, color=(0.95, 0.8, 0.7), alpha=0.35, lw=0)
    else:
        uu, vv = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
        ax.plot_wireframe(c[0] + a[0] * np.cos(uu) * np.sin(vv), c[1] + a[1] * np.sin(uu) * np.sin(vv),
                          c[2] + a[2] * np.cos(vv), color="tan", lw=0.3)
    P, _ = env.hair.positions()
    cmap = plt.get_cmap("viridis")
    Lmax = env.hair.rest_length.max()
    L = env.hair.lengths()
    for i in range(0, len(P), every):
        ax.plot(*P[i].T, color=cmap(L[i] / Lmax), lw=0.5)
    for r in env.robots:
        ax.scatter(*r.tool_pos(env.data), color="red", s=30)
    for z in env.head.keep_out_zones():
        ax.scatter(*z.center, color="orange", s=60, marker="x")
    ax.set_box_aspect((1, 1, 1))
    lim = 0.2
    ax.set_xlim(c[0] - lim, c[0] + lim); ax.set_ylim(c[1] - lim, c[1] + lim); ax.set_zlim(c[2] - lim, c[2] + lim)
    ax.set_title(title)
    return ax


def save_before_after(before_env_snapshot: np.ndarray, env, path: str, title: str = ""):
    """Side-by-side length maps (before/after) plus the 3D result."""
    fig = plt.figure(figsize=(16, 5))
    ax1 = fig.add_subplot(1, 3, 1)
    cur = env.hair.length
    env.hair.length = env.hair.xp.asarray(before_env_snapshot)
    length_map(env, ax1, title="before")
    env.hair.length = cur
    length_map(env, fig.add_subplot(1, 3, 2), title="after")
    scene_3d(env, fig.add_subplot(1, 3, 3, projection="3d"), title="after (3D)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
