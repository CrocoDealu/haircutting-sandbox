# Haircut sandbox (phase 1)

A CPU-only MuJoCo sandbox where one or more robot arms cut simulated hair on a
head to a target length. It is the testbed for the thesis: later phases plug a
planner model (single queried model, multi-agent, or hybrid) into the same API.

Runs on macOS, Linux and Windows. No GPU needed.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                   # 6 tests, < 1 s
python examples/buzz_cut.py --robots 1      # ~10 s, writes buzz_cut.png
python examples/buzz_cut.py --robots 2
mjpython -m haircut_sandbox.viewer --robots 2   # 3D viewer (macOS needs mjpython; elsewhere use python)
```

![2-robot buzz cut: before, after, 3D](docs/buzz_2robots.png)

## What is in the scene

| Part | Model | File |
|---|---|---|
| Head | Ellipsoid (20 x 15.6 x 23 cm) with a hairline and 7 scalp regions: fringe, top, crown, left/right side, back, nape | `head.py` |
| Hair | ~3000 strands. Each is a root + a rest curve that leaves the scalp along the normal and bends back and down; cutting truncates the curve. Kinematic (no dynamics) so it is fast and deterministic | `hair.py` |
| Robots | N ceiling-mounted 6-DoF arms with position-controlled joints, simulated in MuJoCo. One robot sits overhead; several sit on a ring around the head | `scene.py`, `robot.py` |
| Tools | **Clipper** (comb guard: hair under the blade is cut to the tool's height above the skin) and **scissors** (cuts hair wherever the swept blade passes) | `tools.py`, `hair.py` |
| Safety | Keep-out spheres (ears, eyes, neck), skin clearance, arm-through-head, robot-robot contact. Logged per step, optional e-stop | `safety.py` |
| Metric | Per-region mean / std / min / max length, and per-region MAE vs a target, plus over-cut and under-cut fractions | `metrics.py` |

## The API a planner talks to

```python
from haircut_sandbox import HaircutSandbox, SandboxConfig, ToolCommand, REGIONS

env = HaircutSandbox(SandboxConfig(n_robots=2))
obs = env.reset()
# obs = {"step", "time", "tool_pos": {robot: xyz}, "regions": {region: stats}, "halted"}
obs = env.step({0: ToolCommand(target=xyz, cutting=True, max_speed=0.15),
                1: ToolCommand(target=xyz2, cutting=False)})
# + obs["cuts"] (strands cut per robot) and obs["safety_events"]
env.evaluate({r: 0.012 for r in REGIONS})   # target = length per region (m)
```

Each `step` is 20 ms: the sandbox solves IK for each robot (tip position, and
optionally tool orientation via `ToolCommand.approach`), runs MuJoCo physics,
cuts along the path the tool *actually* took, then checks safety.
`env.scalp_point(direction, offset)` gives a point at a set height above the
scalp, which is handy for writing planners.

## Baseline results (`planners.BuzzCutPlanner`, 12 mm buzz cut, 80 mm start)

The scripted baseline splits the head into azimuth sectors (one per robot),
runs bottom-to-top clipper strokes, skips keep-out zones, and (with several
robots) lets robot 0 do the top of the head alone after the others park.

| Robots | Mean abs. error | Over-cut | Sim time | Safety events |
|---|---|---|---|---|
| 1 | 1.27 mm | 0 % | 138 s | 949 arm-through-head steps, 10 near ears |
| 2 | 0.89 mm | 0 % | 86 s | 38 near ears |
| 3 | 0.65 mm | 0 % | 128 s | 3984 robot-robot contact steps, 470 near ears |

Most remaining error is hair left long around the ears, because the baseline
simply avoids the ear zones. These are the gaps the planner model should close:
working around ears safely, keeping one arm from wrapping through the head, and
coordinating 3+ arms without collisions.

## Known limitations (deliberate for phase 1)

- Hair is kinematic: no gravity sag changes after cutting, no strand-strand
  collision, no combing. `Hair.positions()` is the single place to swap in a
  Cosserat-rod / PBD strand model later.
- The head is an ellipsoid, not a scanned mesh (FLAME or a scan can replace
  `Head` as long as it provides distance, normal and region lookups).
- Arms do not physically collide with the head; contact is logged instead.
- Keeping the clipper square to the skin (`--orient-tool`) works but is slow
  and makes the single overhead arm much less accurate; off by default.
- No cameras yet. Perception is a later phase; MuJoCo can render camera images
  once that is needed.

## Moving to the faculty GPUs later

Nothing here needs a GPU. When training RL policies at scale, the same scene
(`build_mjcf`) can be loaded in MuJoCo MJX (JAX, runs on A100/4090), with the
hair cut model rewritten in JAX. Isaac Sim is an option only if photoreal
cameras become necessary.
