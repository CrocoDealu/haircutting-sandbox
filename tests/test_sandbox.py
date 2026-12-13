import numpy as np
import pytest

from haircut_sandbox import REGIONS, HaircutSandbox, SandboxConfig, ToolCommand
from haircut_sandbox.hair import Hair, HairConfig
from haircut_sandbox.head import EllipsoidHead, MeshHead
from haircut_sandbox.metrics import length_error
from haircut_sandbox.styles import PRESETS, random_style
from haircut_sandbox.targets import CLASSIC_TAPER


@pytest.fixture(scope="module")
def mesh_head():
    return MeshHead()


def small_hair(head, n=400, settle=0, style=None, seed=0):
    rng = np.random.default_rng(seed)
    roots, normals, region = head.sample_scalp(n, rng)
    props = (style or PRESETS["medium_uniform"]).generate(head, roots, normals, region, rng)
    return Hair(head, HairConfig(n_strands=n, settle_steps=settle), props, roots, normals, region)


# ---------------------------------------------------------------- head
def test_mesh_sdf_sign_and_surface(mesh_head):
    rng = np.random.default_rng(0)
    roots, normals, region = mesh_head.sample_scalp(2000, rng)
    assert np.abs(mesh_head.sdf(roots)).max() < 2e-3
    assert mesh_head.sdf(mesh_head.center[None])[0] < -0.03
    assert mesh_head.sdf((mesh_head.center + [0, 0, 0.3])[None])[0] > 0.15
    assert (np.einsum("ij,ij->i", mesh_head.normal_at(roots), normals) > 0.8).mean() > 0.97
    counts = np.bincount(region, minlength=len(REGIONS))
    assert (counts > 50).all(), counts


def test_surface_point_offset(mesh_head):
    p = mesh_head.surface_point([0, 0, 1], 0.02)
    assert abs(mesh_head.sdf(p[None])[0] - 0.02) < 2e-3


# ---------------------------------------------------------------- hair physics
def test_hair_inextensible_and_outside_head(mesh_head):
    hair = small_hair(mesh_head, style=PRESETS["long"])
    hair.step(40)
    P, S = hair.positions()
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    assert np.abs(seg - np.diff(S, axis=1)).max() < 1e-6
    assert mesh_head.sdf(P.reshape(-1, 3)).min() > -2e-3


def test_long_hair_falls_under_gravity(mesh_head):
    hair = small_hair(mesh_head, style=PRESETS["long"])
    tips0 = hair.tips()[:, 2].mean()
    hair.step(60)
    assert hair.tips()[:, 2].mean() < tips0 - 0.01


# ---------------------------------------------------------------- cutting
def test_capsule_cut_only_shortens(mesh_head):
    hair = small_hair(mesh_head, n=1500, settle=20)
    before = hair.lengths().copy()
    top = mesh_head.surface_point([0, 0, 1], 0.012)
    n = hair.cut_with_capsule(top - [0.03, 0, 0], top + [0.03, 0, 0], 0.012)
    assert n > 0
    assert (hair.lengths() <= before + 1e-12).all()


@pytest.mark.parametrize("head_kind", ["mesh", "ellipsoid"])
def test_guard_cut_sets_length_to_tool_height(head_kind, mesh_head):
    head = mesh_head if head_kind == "mesh" else EllipsoidHead()
    hair = small_hair(head, n=3000)
    p = head.surface_point([0, 0, 1], 0.02)
    hair.cut_with_guard(p, p, 0.01)
    cut = hair.lengths() < hair.rest_length - 1e-6
    assert cut.sum() > 5
    assert np.allclose(hair.lengths()[cut], 0.02, atol=1.5e-3)


# ---------------------------------------------------------------- styles / target / metric
def test_presets_and_random_styles(mesh_head):
    for name, style in PRESETS.items():
        hair = small_hair(mesh_head, n=600, style=style)
        assert (hair.rest_length > 0).all() and (hair.rest_length <= 0.16).all(), name
    hair = small_hair(mesh_head, n=1500, style=PRESETS["grown_out_undercut"])
    L = hair.region_lengths()
    assert L["top"].mean() > 2 * L["left_side"].mean()
    rng = np.random.default_rng(1)
    names = {random_style(rng).name for _ in range(20)}
    assert len(names) > 3


def test_taper_target_shape():
    u = np.array([[-0.5, 0, -0.33], [0, 1, 0], [0, 0, 1], [0.6, 0, 0.8]])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    nape, side, top, front = CLASSIC_TAPER(u)
    assert nape < side < top < front


def test_metric_counts_infeasible_strands(mesh_head):
    hair = small_hair(mesh_head, n=800, style=PRESETS["grown_out_buzz"])  # 25 mm < 35-45 mm on top
    ev = length_error(hair, CLASSIC_TAPER)
    assert ev["infeasible_frac"] > 0.2
    assert ev["overcut_frac"] == 0.0


# ---------------------------------------------------------------- robots / env
def test_ik_reaches_scalp_points():
    env = HaircutSandbox(SandboxConfig(n_robots=1, hair=HairConfig(n_strands=300, settle_steps=0)))
    for u in ([0, 0, 1], [1, 0, 0.6], [0, 1, 0.2], [-1, 0, -0.2]):
        _, err = env.robots[0].solve_ik(env.data, env.scalp_point(u, 0.02), iters=200)
        assert err < 2e-3


def test_multi_robot_step_and_keep_out():
    env = HaircutSandbox(SandboxConfig(n_robots=3, hair=HairConfig(n_strands=300, settle_steps=0)))
    obs = env.step({r.idx: ToolCommand(target=r.tool_pos(env.data), cutting=False) for r in env.robots})
    assert set(obs["tool_pos"]) == {0, 1, 2}
    ear = [z for z in env.head.keep_out_zones() if z.name == "left_ear"][0]
    kinds = set()
    for _ in range(400):
        obs = env.step({0: ToolCommand(target=ear.center + [0, 0.02, 0], cutting=False, max_speed=0.5)})
        kinds |= {e["kind"] for e in obs["safety_events"]}
    assert "keep_out:left_ear" in kinds


def test_reset_with_random_style_changes_hair():
    env = HaircutSandbox(SandboxConfig(n_robots=1, style="random", hair=HairConfig(n_strands=300, settle_steps=0)))
    a = env.hair.rest_length.copy()
    env.reset(seed=5)
    assert not np.allclose(a, env.hair.rest_length)
