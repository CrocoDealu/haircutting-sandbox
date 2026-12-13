"""Interactive MuJoCo viewer with hair drawn as line segments.

On macOS the passive viewer must be started with ``mjpython`` (ships with the
``mujoco`` pip package):   mjpython -m haircut_sandbox.viewer --robots 2 --style long
On Linux/Windows plain ``python -m haircut_sandbox.viewer`` works.
"""
from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from . import HaircutSandbox, SandboxConfig
from .planners import TargetHaircutPlanner


def draw_hair(scn, env, every: int = 2, max_geoms: int = 9000):
    scn.ngeom = 0
    P, _ = env.hair.positions()
    Lmax = env.hair.rest_length.max()
    L = env.hair.lengths()
    for i in range(0, len(P), every):
        t = L[i] / Lmax
        rgba = np.array([0.25 + 0.5 * t, 0.15 + 0.3 * t, 0.05, 1.0], dtype=np.float32)
        for k in range(0, P.shape[1] - 1, 3):
            if scn.ngeom >= max_geoms:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 1.5, P[i, k], P[i, min(k + 3, P.shape[1] - 1)])
            scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, default=1)
    ap.add_argument("--style", default="medium_uniform", help="starting style preset or 'random'")
    args = ap.parse_args()
    env = HaircutSandbox(SandboxConfig(n_robots=args.robots, style=args.style))
    planner = TargetHaircutPlanner(env)
    obs = env.observe()
    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        while v.is_running() and not planner.done:
            t0 = time.time()
            obs = env.step(planner.act(obs))
            if env.step_count % 3 == 0:
                with v.lock():
                    draw_hair(v.user_scn, env)
                v.sync()
            time.sleep(max(0.0, env.cfg.control_dt - (time.time() - t0)))
    print(env.evaluate())


if __name__ == "__main__":
    main()
