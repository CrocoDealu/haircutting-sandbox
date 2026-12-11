"""Minimal template for plugging in your own decision maker (scripted, RL or an LLM).

Every control tick the agent receives an observation dict and returns one
ToolCommand per robot it wants to move. Here: a toy agent that trims only the
'top' region to 30 mm by hovering the clipper over a few points.
"""
import numpy as np

from haircut_sandbox import HaircutSandbox, SandboxConfig, ToolCommand

env = HaircutSandbox(SandboxConfig(n_robots=1))
targets = [env.scalp_point(u, 0.030) for u in ([0.2, 0, 1], [0, 0.2, 1], [-0.2, 0, 1], [0, -0.2, 1], [0, 0, 1])]
obs = env.observe()
for target in targets:
    for _ in range(150):
        obs = env.step({0: ToolCommand(target=target, cutting=True, max_speed=0.1)})
        if np.linalg.norm(obs["tool_pos"][0] - target) < 0.003:
            break
print({k: round(v["mean_mm"], 1) for k, v in obs["regions"].items()})
print(env.evaluate({"top": 0.030}))
