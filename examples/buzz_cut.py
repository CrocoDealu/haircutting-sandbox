"""Run the scripted buzz-cut baseline and save a before/after figure.

    python examples/buzz_cut.py --robots 1 --guard 0.012
    python examples/buzz_cut.py --robots 3
"""
import argparse
import json
import time

from haircut_sandbox import REGIONS, HaircutSandbox, SandboxConfig
from haircut_sandbox.planners import BuzzCutPlanner
from haircut_sandbox.render import save_before_after

ap = argparse.ArgumentParser()
ap.add_argument("--robots", type=int, default=1)
ap.add_argument("--guard", type=float, default=0.012, help="target length in metres")
ap.add_argument("--orient-tool", action="store_true", help="also keep the clipper square to the skin")
ap.add_argument("--out", default="buzz_cut.png")
args = ap.parse_args()

env = HaircutSandbox(SandboxConfig(n_robots=args.robots))
before = env.hair.lengths().copy()
planner = BuzzCutPlanner(env, guard=args.guard, orient_tool=args.orient_tool)
obs = env.observe()
t = time.time()
while not planner.done and env.step_count < 40_000:
    obs = env.step(planner.act(obs))
    if env.step_count % 1000 == 0:
        print(f"step {env.step_count}  waypoints left {[len(q) for q in planner.queues]}")

result = env.evaluate({r: args.guard for r in REGIONS})
result["wall_s"] = round(time.time() - t, 1)
result["waypoints_skipped"] = planner.skipped
print(json.dumps(result, indent=2))
print(json.dumps(env.observe()["regions"], indent=2))
save_before_after(before, env, args.out,
                  f"{args.robots} robot(s), target {args.guard * 1000:.0f} mm, "
                  f"MAE {result['overall_mae_mm']:.2f} mm, sim time {result['sim_time_s']:.0f} s")
print("saved", args.out)
