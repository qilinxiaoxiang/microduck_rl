"""Near-ball presses and the near_pose reward (src/mjlab_microduck/tasks/cmu_press_commands.py --near-press-share).

CPU only, no training, seconds. Run from microduck_rl with `python -m pytest -s cmu/finetune/kaggle/test_near_press.py`.
"""
import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TEAM / "tests"))

import mjlab_microduck.tasks  # noqa: E402,F401
from mjlab_microduck.tasks import cmu_press_commands as pc  # noqa: E402
import scratch_worker as sw  # noqa: E402
from test_scratch_worker_cfg import cfg_diff  # noqa: E402

NEAR = ("--settled-start-share", "1.0", "--press-path", "deployed", "--near-press-share")
DT = 0.02


def _args(*argv):
    ap = argparse.ArgumentParser()
    pc.add_press_arguments(ap)
    return ap.parse_args(list(argv))


def _stub(n, near="1.0", settled="1.0", head="0.0", seed=0, extra=()):
    torch.manual_seed(seed)
    cfg = sw.make_env_cfg("current", conditions="official")
    a = ["--settled-start-share", settled, "--press-path", "deployed", "--phone-head-share", head,
         "--near-press-share", near, *extra]
    pc.apply_press_options(cfg, _args(*a))
    data = SimpleNamespace(root_link_lin_vel_b=torch.zeros(n, 3), root_link_ang_vel_b=torch.zeros(n, 3),
                           heading_w=torch.zeros(n), root_link_pos_w=torch.zeros(n, 3),
                           root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1))
    robot = SimpleNamespace(data=data, write_root_state_to_sim=lambda *a, **k: None)
    terms = {}
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=DT, scene={"robot": robot},
                          command_manager=SimpleNamespace(get_term=lambda name: terms[name]))
    twist = cfg.commands["twist"].build(env)
    terms["twist"] = twist
    hp = cfg.commands["head_pose"]
    hp.ranges = ((-1.1, 1.1), (-1.1, 1.1), (-1.4, 1.4), (-0.31, 0.31))  # today's final head ranges
    headt = hp.build(env)
    terms["head_pose"] = headt
    ids = torch.arange(n)
    twist.reset(ids)
    headt.reset(ids)
    return twist, headt, data, cfg, env


def _tick(twist, headt):
    twist.compute(DT)
    headt.compute(DT)


# --- cfg ---------------------------------------------------------------------------------------------------------------
def test_near_share_zero_leaves_a_settled_cfg_identical():
    on = ("--settled-start-share", "0.5", "--press-path", "deployed")
    a, b = sw.make_env_cfg("current", conditions="robot"), sw.make_env_cfg("current", conditions="robot")
    pc.apply_press_options(a, _args(*on))
    pc.apply_press_options(b, _args(*on, "--near-press-share", "0"))
    assert cfg_diff(a, b) == [] and "near_pose" not in b.rewards
    assert type(b.commands["head_pose"]) is type(a.commands["head_pose"])


def test_near_on_adds_only_the_reward_and_the_command_fields():
    a, b = sw.make_env_cfg("current", conditions="robot"), sw.make_env_cfg("current", conditions="robot")
    pc.apply_press_options(a, _args(*NEAR[:4]))
    pc.apply_press_options(b, _args(*NEAR, "0.5", "--near-pose-sigma", "0.04", "0.2", "--near-pose-weight", "1.5"))
    paths = {p for p, _ in cfg_diff(a, b)}
    assert paths and all(p.startswith(("commands['twist']", "commands['head_pose']", "rewards")) for p in paths), paths
    t = b.commands["twist"]
    assert (t.near_press_share, t.near_pose_sigma, t.near_pose_weight) == (0.5, (0.04, 0.2), 1.5)
    r = b.rewards["near_pose"]
    assert r.func is pc.near_pose_reward and r.weight == 1.5
    assert set(b.rewards) - set(a.rewards) == {"near_pose"}
    for k in a.rewards:  # stock rewards untouched
        assert cfg_diff(a.rewards[k], b.rewards[k]) == [], k
    rec = pc.press_record(_args(*NEAR, "0.5", "--near-pose-sigma", "0.04", "0.2", "--near-pose-weight", "1.5"))
    nr = rec["near"]
    assert rec["near_press_share"] == 0.5 and nr["reward"]["sigma_m"] == 0.04 and nr["reward"]["sigma_rad"] == 0.2
    assert nr["reward"]["weight"] == 1.5 and nr["hold_s"] == [0.4, 1.6] and nr["dwell_s"] == [0.5, 2.0]
    assert nr["head"]["look_down_p"] == 0.7 and nr["kinds"] == list(pc.NEAR_KINDS)


@pytest.mark.parametrize("bad", [
    ("--near-press-share", "0.5"),  # no settled envs
    ("--settled-start-share", "0.5", "--near-press-share", "0.5"),  # raw path
    ("--settled-start-share", "0.5", "--press-path", "deployed", "--near-press-share", "1.5"),
    ("--settled-start-share", "0.5", "--press-path", "deployed", "--near-press-share", "-0.1"),
    ("--settled-start-share", "0.5", "--press-path", "deployed", "--near-pose-weight", "2"),  # needs a share
    ("--settled-start-share", "0.5", "--press-path", "deployed", "--near-pose-sigma", "0.05", "0.1"),
    ("--settled-start-share", "0.5", "--press-path", "deployed", "--near-press-share", "0.5",
     "--near-pose-sigma", "0", "0.1"),
    ("--settled-start-share", "0.5", "--press-path", "deployed", "--near-press-share", "0.5",
     "--near-pose-weight", "0"),
])
def test_flag_checks(bad):
    with pytest.raises(SystemExit):
        pc.apply_press_options(sw.make_env_cfg("stock"), _args(*bad))


# --- draws -------------------------------------------------------------------------------------------------------------
def test_near_kinds_in_range_one_component_equal_shares():
    n = 12_000
    torch.manual_seed(1)
    w, k = pc.draw_near_twist(n, "cpu")
    nz = (w != 0).sum(dim=1)
    assert torch.equal(nz, torch.ones_like(nz)), "exactly one nonzero twist component"
    assert "near_back" not in pc.NEAR_KINDS and len(pc.NEAR_KINDS) == 5
    assert float(w[:, 0].min()) >= 0.0, "no backward near press"
    shares = torch.bincount(k, minlength=5).float() / n
    assert (shares - 1 / 5).abs().max() < 0.02, shares
    rng = {0: (0, pc.NEAR_VX, 1), 1: (1, pc.NEAR_VY, 1), 2: (1, pc.NEAR_VY, -1),
           3: (2, pc.NEAR_WZ, 1), 4: (2, pc.NEAR_WZ, -1)}
    for kind, (c, (lo, hi), sgn) in rng.items():
        v = w[k == kind, c] * sgn
        assert float(v.min()) >= lo and float(v.max()) <= hi, (kind, float(v.min()), float(v.max()))


def test_near_stop_reason():
    row = dict(near_pos_err_m=0.07)
    assert sw.near_stop_reason(0, 0.06, 400, row) is None, "off"
    assert sw.near_stop_reason(400, 0.06, 350, row) is None, "only at the named iteration"
    assert "0.07" in sw.near_stop_reason(400, 0.06, 400, row)
    assert sw.near_stop_reason(400, 0.06, 400, dict(near_pos_err_m=0.05)) is None
    assert "missing" in sw.near_stop_reason(400, 0.06, 400, dict(near_pos_err_m=float("nan")))
    assert "missing" in sw.near_stop_reason(400, 0.06, 400, {})
    assert "missing" in sw.near_stop_reason(400, 0.06, 400, None)


def test_presses_holds_and_dwells_of_near_envs():
    n = 2000
    twist, headt, data, _, _ = _stub(n, near="1.0")
    assert bool(twist.is_near_env.all())
    assert float(twist.dwell.min()) >= 0.5 and float(twist.dwell.max()) <= 2.0
    twist._draw_press(torch.arange(n))  # noqa: SLF001
    assert float(twist.hold.min()) >= 0.4 and float(twist.hold.max()) <= 1.6
    assert bool((twist.kind >= len(pc.KINDS)).all())
    nz = (twist.want != 0).sum(dim=1)
    assert torch.equal(nz, torch.ones_like(nz))
    assert float(twist.want[:, :2].abs().max()) <= 0.12 and float(twist.want[:, 2].abs().max()) <= 0.5


def test_non_near_settled_envs_keep_todays_presses_and_get_no_near_reward():
    n = 4000
    twist, headt, data, _, _ = _stub(n, near="0.5", seed=2)
    share = float(twist.is_near_env.float().mean())
    assert abs(share - 0.5) < 0.04, share
    other = ~twist.is_near_env
    assert float(twist.dwell[other].min()) >= pc.DWELL_S[0] and float(twist.dwell[other].max()) <= pc.DWELL_S[1]
    twist._draw_press(torch.arange(n))  # noqa: SLF001
    w = twist.want[other]
    assert bool((twist.kind[other] < len(pc.KINDS)).all())
    ok = (w[:, 0] == pc.PRESS_VX) | torch.isclose(w[:, 0], torch.tensor(-0.2)) | torch.isclose(w[:, 0], torch.tensor(-0.4)) \
        | (w[:, 2].abs() == 0.5) | (w[:, 2].abs() == 1.0)
    assert bool(ok.all()) and bool((w[:, 1] == 0).all())
    assert float(twist.hold[other].min()) >= pc.HOLD_S[0]
    data.root_link_pos_w[:, 0] = 0.05  # every robot 5 cm off its target
    r = twist.near_reward()
    assert bool((r[other] == 0).all()) and bool((r[twist.is_near_env] > 0).all())
    # the head of a non-near, non-phone env is the stock draw (this term leaves it alone)
    assert not bool(twist.head_active[other].any())


# --- target and reward -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("heading", [0.0, math.pi / 2, -2.5])
def test_target_integration(heading):
    xy, yaw = torch.zeros(1, 2), torch.full((1,), heading)
    for _ in range(50):  # 1 s
        xy, yaw = pc.integrate_target(xy, yaw, torch.tensor([[0.1, 0.0, 0.0]]), DT)
    assert torch.allclose(xy[0], torch.tensor([0.1 * math.cos(heading), 0.1 * math.sin(heading)]), atol=1e-6)
    assert torch.allclose(yaw, torch.tensor([heading]), atol=1e-7)
    xy, yaw = torch.zeros(1, 2), torch.full((1,), heading)
    for _ in range(50):
        xy, yaw = pc.integrate_target(xy, yaw, torch.tensor([[0.0, 0.0, 0.3]]), DT)
    assert torch.allclose(yaw - heading, torch.tensor([0.3]), atol=1e-6) and float(xy.abs().max()) == 0.0
    # sideways: vy 0.1 for 1 s moves 0.1 m to the left of the heading
    xy, yaw = torch.zeros(1, 2), torch.full((1,), heading)
    for _ in range(50):
        xy, yaw = pc.integrate_target(xy, yaw, torch.tensor([[0.0, 0.1, 0.0]]), DT)
    assert torch.allclose(xy[0], torch.tensor([-0.1 * math.sin(heading), 0.1 * math.cos(heading)]), atol=1e-6)


def test_reward_values():
    s = pc.NEAR_POSE_SIGMA
    v0 = pc.near_pose_value(torch.zeros(1), torch.zeros(1))
    assert torch.allclose(v0, torch.tensor([3.0]))
    v1 = pc.near_pose_value(torch.tensor([s[0] ** 2]), torch.zeros(1))
    assert torch.allclose(v1, torch.tensor([2 * math.exp(-1) + 1]))
    v2 = pc.near_pose_value(torch.zeros(1), torch.tensor([s[1]]))
    assert torch.allclose(v2, torch.tensor([2 + math.exp(-1)]))


def test_target_follows_the_delivered_twist_and_stops_after_release():
    n = 64
    twist, headt, data, _, env = _stub(n)
    _tick(twist, headt)  # anchors at the (stub) pose
    assert float(twist.near_xy.abs().max()) == 0.0
    # force a forward press of 0.1 m/s for 1 s on every env, from heading 0 at (0, 0)
    twist.phase[:] = pc.PRESS
    twist.want[:] = torch.tensor([0.1, 0.0, 0.0])
    twist.hold[:] = 1.0
    twist.press_t[:] = 0.0
    integ = torch.zeros(n)
    for _ in range(50 + 150):  # 1 s press, then 3 s after release
        prev = twist.vel_command_b[:, 0].clone()
        _tick(twist, headt)
        integ += twist.vel_command_b[:, 0] * DT
        assert torch.allclose(twist.near_xy[:, 0], integ, atol=1e-6)  # the target integrates what the policy sees
        if bool((twist.phase == pc.PRESS).any()) is False and float(prev.abs().max()) == 0.0:
            break
    assert bool((twist.vel_command_b == 0).all()), "the delivered twist decays to exactly zero"
    x_end = twist.near_xy[:, 0].clone()
    assert float(x_end.min()) > 0.09 and float(x_end.max()) < 0.11  # EMA: the target ends near 0.1 m
    for _ in range(20):
        if bool((twist.phase == pc.PRESS).any()):
            break
        _tick(twist, headt)
        assert torch.equal(twist.near_xy[:, 0], x_end) or bool((twist.phase == pc.PRESS).any())
    # reward on the target (robot standing on it) is the maximum
    data.root_link_pos_w[:, 0] = twist.near_xy[:, 0]
    data.root_link_pos_w[:, 1] = twist.near_xy[:, 1]
    data.heading_w[:] = twist.near_yaw
    assert torch.allclose(twist.near_reward(), torch.full((n,), 3.0))


def test_pose_error_metric_after_release():
    n = 32
    twist, headt, data, _, _ = _stub(n)
    _tick(twist, headt)
    twist.phase[:] = pc.PRESS
    twist.want[:] = torch.tensor([0.0, 0.0, 0.3])
    twist.hold[:] = 0.5
    twist.press_t[:] = 0.0
    data.root_link_pos_w[:, 0] = 0.02  # robot 2 cm off, heading stays 0
    data.root_link_lin_vel_b[:, 0] = 1.0  # never quiet: no new press before the max wait
    for _ in range(int((0.5 + 1.2) / DT)):
        _tick(twist, headt)
    st = twist.near_stats()
    assert twist._nr_samples == n  # noqa: SLF001
    assert abs(st["near_pos_err_m"] - 0.02) < 1e-6
    # the stub never turns, so the brain's in-place feedback (turn = vtheta + 3 err, held heading up to ARC_LEAD ahead)
    # raises the delivered wz above 0.3 and the target integrates that: more than 0.3 x 0.5 s, at most 1.25 x 0.5 s
    yaw_t = float(twist.near_yaw.mean())
    assert 0.15 < yaw_t < 0.63 and abs(st["near_yaw_err_rad"] - yaw_t) < 0.02
    ts = twist.tick_stats()
    assert ts["near_share"] == 1.0 and set(pc.NEAR_STAT_NAMES) <= set(ts) and "near_pose_reward_per_s" in ts
    assert tuple(twist.window_stats) == pc.NEAR_STAT_NAMES
    twist.reset_near_stats()
    assert math.isnan(twist.near_stats()["near_pos_err_m"])


def test_built_env_computes_near_pose_on_near_envs_only():
    from mjlab.envs import ManagerBasedRlEnv
    cfg = sw.make_env_cfg("current", conditions="official")
    pc.apply_press_options(cfg, _args(*NEAR, "0.5"))
    cfg.scene.num_envs = 8
    cfg.seed = 5
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        rm = env.reward_manager
        names = list(rm.active_terms)
        assert "near_pose" in names and "track_linear_velocity" in names
        twist = env.command_manager.get_term("twist")
        act = env.action_manager.get_term("joint_pos").action_dim
        for _ in range(10):
            obs, *_ = env.step(torch.zeros(8, act))
        a = obs["actor"] if isinstance(obs, dict) else obs
        assert a.shape[1] == 61
        i = names.index("near_pose")
        r = rm._step_reward[:, i]  # noqa: SLF001  weighted value per s
        near = twist.is_near_env
        assert bool((r[~near] == 0).all()) and bool((r[near] > 0).all()) and bool((r <= 3.0 + 1e-5).all())
        print(f"\n[built env] near {near.tolist()}  near_pose per s {r.tolist()}")
    finally:
        env.close()


# --- head --------------------------------------------------------------------------------------------------------------
def test_look_down_head_draw():
    torch.manual_seed(0)
    h = pc.near_look_down(5000, "cpu")
    assert torch.allclose(h[:, 0], torch.full((5000,), -0.75 - 0.3491))  # -1.0991, inside the 1.10 clip
    hp_abs = h[:, 1] + 0.3491
    assert float(hp_abs.min()) >= 0.5 - 1e-6 and float(hp_abs.max()) <= min(1.45, 0.3491 + 1.10) + 1e-6
    assert float(h[:, 1].max()) <= 1.10 + 1e-7 and bool((h[:, 2:] == 0).all())
    n = 3000
    twist, headt, data, _, _ = _stub(n)
    look = twist.head_active
    assert abs(float(look.float().mean()) - 0.7) < 0.04
    for _ in range(60):  # 1.2 s: the EMA is within 1e-5 of the target
        _tick(twist, headt)
    cmd = headt.command
    lk = twist.head_active  # still the episode-start draw unless a press released and redrew
    assert torch.allclose(cmd[lk, 0], torch.full((int(lk.sum()),), -0.75 - 0.3491), atol=1e-4)
    assert bool((cmd[lk, 2:] == 0).all())
    assert float((cmd[~lk] != 0).sum(dim=1).float().mean()) > 3.9  # the others keep today's four-way uniform draw
