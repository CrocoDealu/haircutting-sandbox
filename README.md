# Haircut sandbox

A MuJoCo sandbox where one or more robot arms cut simulated hair on a
realistic head. The thesis task is **one target haircut produced from many
different starting hairstyles**. Later phases plug a planner model (single
queried model, multi-agent, or hybrid) into the same API.

It runs on the CPU (macOS, Linux, Windows). An optional CuPy backend can run
the hair physics on an NVIDIA GPU.

![Classic taper cut from a shaggy, uneven start by 2 robots](docs/taper_from_shaggy.png)

## Install and run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                              # 13 tests, ~5 s
python examples/haircut.py --style shaggy_uneven --robots 2   # ~2 min, writes haircut.png
python examples/haircut.py --style random --seed 7
python examples/benchmark_styles.py --robots 1 2       # every preset, results table
mjpython -m haircut_sandbox.viewer --robots 2 --style long    # 3D viewer (macOS needs mjpython)
```

On first use, the head's distance field takes about 40 s to build. It is then
cached in `~/.cache/haircut_sandbox`.

## What is in the scene

| Part | Model | File |
|---|---|---|
| Head | Head and neck from the CC0 MakeHuman base mesh, 8k triangles, with a 4 mm signed-distance field for distances, normals and collisions. 7 scalp regions: fringe, top, crown, left/right side, back, nape. `EllipsoidHead` from v1 is still available (`SandboxConfig(head="ellipsoid")`) | `head.py`, `assets/` |
| Hair | ~2500 strands of 5 mm segments (up to 16 cm). Each step: gravity and damping, then a follow-the-leader pass (Müller et al. 2012) that keeps segment lengths exact, applies per-strand bending stiffness, holds the follicle angle at the root and pushes nodes out of the head. About 70 ms per hair step on a laptop CPU. By default it runs every 5 control steps (`hair_every`), or set `hair_every=0` to turn it off | `hair.py` |
| Starting styles | 9 presets (`grown_out_buzz`, `short_uniform`, `medium_uniform`, `long`, `grown_out_undercut`, `side_part`, `fringe_forward`, `shaggy_uneven`, `botched_home_cut`) plus `random_style()`. A style sets length per region, smooth unevenness, shorter patches, comb direction, root angle and stiffness | `styles.py` |
| Target | `CLASSIC_TAPER`: nape 6 mm, then sides and back 12 mm, blending into a 35 mm top and a 45 mm fringe. Any function from scalp direction to length can be a target | `targets.py` |
| Robots | N ceiling-mounted 6-DoF arms with position-controlled joints. IK with tool-position priority, optional tool orientation, and null-space head avoidance | `scene.py`, `robot.py` |
| Tools | **Clipper** with comb guard (cuts the strands under it to the tool's height above the skin) and **scissors** (cuts the simulated strands wherever the blade passes) | `tools.py`, `hair.py` |
| Safety | Keep-out zones (ears, eyes, neck), skin clearance, arm through head, robot-robot contact | `safety.py` |
| Metric | Error against the target per region and overall. The *cuttable-strand* error ignores strands that started shorter than the target. Also reports the fraction of strands that started too short, were over-cut or were under-cut | `metrics.py` |

## The API a planner talks to

```python
from haircut_sandbox import HaircutSandbox, SandboxConfig, ToolCommand

env = HaircutSandbox(SandboxConfig(n_robots=2, style="random"))
obs = env.reset(seed=3)                     # new client, new starting style
obs = env.step({0: ToolCommand(target=xyz, cutting=True), 1: ToolCommand(target=xyz2, cutting=False)})
env.evaluate()                              # vs CLASSIC_TAPER
env.target_length(xyz)                      # target at the scalp point under xyz
env.scalp_point(direction, offset)          # point `offset` m above the skin
```

## Baseline: classic taper from every preset (`TargetHaircutPlanner`)

The scripted planner reuses the v1 strokes and holds the clipper at the target
length. It uses the *local maximum* of the target under its footprint, so it
never cuts a strand shorter than its target. It ignores the starting style.

| Robots | Starting style | Error (mm) | Error, cuttable strands (mm) | Too short at start | Over-cut | Under-cut |
|---|---|---|---|---|---|---|
| 1 | grown_out_buzz | 1.0 | 2.2 | 57 % | 0 % | 8 % |
| 1 | short_uniform | 2.8 | 2.8 | 0 % | 0 % | 12 % |
| 1 | medium_uniform | 3.7 | 3.7 | 0 % | 0 % | 12 % |
| 1 | long | 5.1 | 5.1 | 0 % | 0 % | 12 % |
| 1 | grown_out_undercut | 1.4 | 1.5 | 3 % | 0 % | 11 % |
| 1 | side_part | 3.5 | 3.5 | 0 % | 0 % | 12 % |
| 1 | fringe_forward | 3.2 | 3.2 | 0 % | 0 % | 12 % |
| 1 | shaggy_uneven | 3.6 | 3.6 | 0 % | 0 % | 12 % |
| 1 | botched_home_cut | 2.4 | 2.5 | 5 % | 0 % | 12 % |
| 2 | grown_out_buzz | 1.0 | 2.3 | 57 % | 0 % | 9 % |
| 2 | short_uniform | 2.6 | 2.6 | 0 % | 1 % | 12 % |
| 2 | medium_uniform | 3.4 | 3.4 | 0 % | 1 % | 12 % |
| 2 | long | 4.4 | 4.4 | 0 % | 1 % | 12 % |
| 2 | grown_out_undercut | 1.3 | 1.3 | 3 % | 1 % | 11 % |
| 2 | side_part | 3.3 | 3.3 | 0 % | 1 % | 12 % |
| 2 | fringe_forward | 3.0 | 3.0 | 0 % | 1 % | 12 % |
| 2 | shaggy_uneven | 3.4 | 3.4 | 0 % | 1 % | 12 % |
| 2 | botched_home_cut | 2.2 | 2.3 | 5 % | 1 % | 12 % |

The cut takes 148 s of simulated time with 1 robot and 93 s with 2. A full run
takes about 2 minutes of wall time with hair physics on. The scripted planner
moves identically for every style, so the safety counts do not depend on the
style. With 1 robot there are 875 arm-through-head steps and about 80 near the
ears. With 2 robots there are 107 and 76.

What the numbers show:
- Most of the error is hair left long **behind the ears**, because the
  baseline simply skips the ear keep-out zones. The error therefore grows with
  the starting length.
- The **taper blend** is left slightly long (the 12 % under-cut), because the
  "never over-cut" rule is conservative.
- When hair starts **shorter than the target** (grown-out buzz), the top
  cannot reach 35 mm. The metric reports this separately, so it is not
  counted as a planner error.

A planner that sees the hair and works around the ears closes these gaps.

## Hair physics: design and limits

- It is kinematic-plus-dynamics: gravity, damping, bending, inextensibility
  and head collision. It has no strand-strand collision, no friction, no curls
  and no combing during the cut yet.
- The clipper model cuts by root position under the comb guard, as a real
  clipper does. Scissors cut the simulated strand geometry, so they depend on
  how the hair actually hangs.
- The GPU path (`HairConfig(backend="cupy")`, `pip install -e ".[gpu]"`) uses
  the same code on CuPy arrays. It is **untested**: no GPU was available
  while building this.

## Assets and licences

`haircut_sandbox/assets/head.obj` is cropped from the MakeHuman base mesh
(hm08, `makehuman/data/3dobjs/base.obj`), which the MakeHuman project released
as CC0. `assets/build_head.py` regenerates it.
