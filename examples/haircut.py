"""Cut the target haircut (classic taper) from a chosen starting style.

    python examples/haircut.py --style shaggy_uneven --robots 2
    python examples/haircut.py --style random --seed 7
"""
import argparse
import json
import time

from haircut_sandbox import HaircutSandbox, SandboxConfig
from haircut_sandbox.planners import TargetHaircutPlanner
from haircut_sandbox.render import save_before_after
from haircut_sandbox.styles import PRESETS

ap = argparse.ArgumentParser()
ap.add_argument("--style", default="medium_uniform", help=f"'random' or one of {list(PRESETS)}")
ap.add_argument("--robots", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-physics", action="store_true")
ap.add_argument("--out", default="haircut.png")
args = ap.parse_args()

env = HaircutSandbox(SandboxConfig(n_robots=args.robots, style=args.style, seed=args.seed,
                                   hair_every=0 if args.no_physics else 5))
print("starting style:", env.style.name, "| target:", env.cfg.target.describe())
before = env.hair.lengths().copy()
planner = TargetHaircutPlanner(env)
obs, t = env.observe(), time.time()
while not planner.done and env.step_count < 30_000:
    obs = env.step(planner.act(obs))
    if env.step_count % 1000 == 0:
        print(f"step {env.step_count}  waypoints left {[len(q) for q in planner.queues]}")
env.hair.step(30)  # let the hair settle after the last cut
res = env.evaluate()
res["wall_s"] = round(time.time() - t, 1)
print(json.dumps(res, indent=2))
save_before_after(before, env, args.out, f"{env.style.name} -> {env.cfg.target.name}, {args.robots} robot(s), "
                  f"MAE {res['overall_mae_mm']:.1f} mm")
print("saved", args.out)
