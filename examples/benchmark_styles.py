"""One target haircut from many starting styles: run the scripted baseline on
every preset (and optionally random styles) and write a results table.

    python examples/benchmark_styles.py --robots 1 2 --workers 4
    python examples/benchmark_styles.py --random 20 --robots 2
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

from haircut_sandbox import HaircutSandbox, SandboxConfig
from haircut_sandbox.planners import TargetHaircutPlanner
from haircut_sandbox.styles import PRESETS


def run(job):
    robots, style, seed, physics = job
    env = HaircutSandbox(SandboxConfig(n_robots=robots, style=style, seed=seed, hair_every=5 if physics else 0))
    planner = TargetHaircutPlanner(env)
    obs, t = env.observe(), time.time()
    while not planner.done and env.step_count < 30_000:
        obs = env.step(planner.act(obs))
    ev = env.evaluate()
    return {"robots": robots, "style": env.style.name, "seed": seed, "wall_s": round(time.time() - t, 1),
            "waypoints_skipped": planner.skipped, **ev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--random", type=int, default=0, help="also run N random styles")
    ap.add_argument("--no-physics", action="store_true", help="skip hair dynamics (faster)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="benchmark_styles.json")
    args = ap.parse_args()
    jobs = [(r, s, 0, not args.no_physics) for r in args.robots for s in PRESETS]
    jobs += [(r, "random", 100 + k, not args.no_physics) for r in args.robots for k in range(args.random)]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(run, jobs))
    json.dump(results, open(args.out, "w"), indent=1)
    print("| robots | starting style | MAE (mm) | MAE, cuttable strands (mm) | too short at start | over-cut | under-cut | sim time (s) | safety events |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        saf = ", ".join(f"{k} {v}" for k, v in r["safety"].items()) or "none"
        print(f"| {r['robots']} | {r['style']} | {r['overall_mae_mm']:.1f} | {r['feasible_mae_mm']:.1f} | "
              f"{r['infeasible_frac']:.0%} | {r['overcut_frac']:.0%} | {r['undercut_frac']:.0%} | "
              f"{r['sim_time_s']:.0f} | {saf} |")


if __name__ == "__main__":
    main()
