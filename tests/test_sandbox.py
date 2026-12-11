import numpy as np

from haircut_sandbox import REGIONS, HaircutSandbox, SandboxConfig, ToolCommand
from haircut_sandbox.hair import Hair, HairConfig
from haircut_sandbox.head import Head


def test_hair_regions_cover_scalp():
    hair = Hair(Head(), HairConfig(n_strands=2000))
    counts = {r: len(v) for r, v in hair.region_lengths().items()}
    assert all(counts[r] > 50 for r in REGIONS), counts


def test_strands_stay_outside_head():
    head = Head()
    hair = Hair(head, HairConfig(n_strands=500))
    P, _ = hair.positions()
    assert (head.scaled_radius(P.reshape(-1, 3)) >= 0.999).all()


def test_capsule_cut_only_shortens():
    hair = Hair(Head(), HairConfig(n_strands=1000))
    before = hair.length.copy()
    top = Head().center + np.array([0, 0, 0.115 + 0.012])
    n = hair.cut_with_capsule(top - [0.03, 0, 0], top + [0.03, 0, 0], 0.01)
    assert n > 0
    assert (hair.length <= before + 1e-12).all()


def test_guard_cut_sets_length_to_tool_height():
    head = Head()
    hair = Hair(head, HairConfig(n_strands=3000))
    p = head.center + np.array([0, 0, head.axes[2] + 0.02])
    hair.cut_with_guard(p, p, 0.01)
    cut = hair.length < hair.rest_length - 1e-6
    assert cut.sum() > 5
    assert np.allclose(hair.length[cut], 0.02, atol=1e-3)


def test_ik_reaches_scalp_points():
    env = HaircutSandbox(SandboxConfig(n_robots=1))
    for u in ([0, 0, 1], [1, 0, 0.6], [0, 1, 0.2], [-1, 0, -0.2]):
        _, err = env.robots[0].solve_ik(env.data, env.scalp_point(u, 0.02), iters=200)
        assert err < 2e-3


def test_multi_robot_step_and_keep_out():
    env = HaircutSandbox(SandboxConfig(n_robots=3))
    obs = env.step({i: ToolCommand(target=t, cutting=False) for i, t in obs_targets(env).items()})
    assert set(obs["tool_pos"]) == {0, 1, 2}
    # drive robot 0 into the left ear zone and expect a safety event
    ear = [z for z in env.head.keep_out_zones() if z.name == "left_ear"][0]
    kinds = set()
    for _ in range(400):
        obs = env.step({0: ToolCommand(target=ear.center + [0, 0.02, 0], cutting=False, max_speed=0.5)})
        kinds |= {e["kind"] for e in obs["safety_events"]}
    assert "keep_out:left_ear" in kinds


def obs_targets(env):
    return {r.idx: r.tool_pos(env.data) for r in env.robots}
