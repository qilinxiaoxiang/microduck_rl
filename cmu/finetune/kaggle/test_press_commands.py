"""Settled-start presses, the deployed command path and the phone head (src/mjlab_microduck/tasks/cmu_press_commands.py).

CPU only, no training. Run from microduck_rl with `python -m pytest -s cmu/finetune/kaggle/test_press_commands.py`.
  - all three options off: the env cfg equals the cfg built without them, term by term (cfg_diff)
  - replay: recorded robot presses (s2-routine slices) through heading_hold.BrainTurnLaw against the logged turn
    input, and the smoothed vx against walk_wired.smooth_walk_cmd; skipped when the robotics checkout is not beside
  - settled start on a stub robot: no press while not quiet, exact zero before a press, equal press shares
  - phone head: exactly one non-default head command within the clip
  - slots and signs on a built env: twist in actor inputs 48-50, head in 51-54, left turn positive
"""
import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[2]
ROBOTICS_SIM = TEAM.parent  # .../microduck-sim
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TEAM / "tests"))

import mjlab_microduck.tasks  # noqa: E402,F401
from mjlab_microduck.heading_hold import BrainTurnLaw  # noqa: E402
from mjlab_microduck.tasks import cmu_press_commands as pc  # noqa: E402
import scratch_worker as sw  # noqa: E402
from test_scratch_worker_cfg import cfg_diff  # noqa: E402

SLICES = ROBOTICS_SIM / "extensions/battery-walk-20261122/robot-logs-20261123/s2-routine/slices"
BRAIN_DIR = ROBOTICS_SIM / "guide/firmware/mac"
HH_ROBOT = dict(heading_hold=1.0, heading_hold_gain=(3.0, 4.5), heading_hold_law="brain", heading_hold_trim=0.35,
                press_speed_share=0.5)


def _args(*argv):
    ap = argparse.ArgumentParser()
    pc.add_press_arguments(ap)
    return ap.parse_args(list(argv))


# --- 1. all off = today's cfg --------------------------------------------------------------------------------------
@pytest.mark.parametrize("model,cond,hh", [("stock", "official", {}), ("current", "robot", HH_ROBOT)])
def test_all_off_leaves_the_cfg_identical(model, cond, hh):
    a, b = sw.make_env_cfg(model, conditions=cond, **hh), sw.make_env_cfg(model, conditions=cond, **hh)
    twist_before = a.commands["twist"]
    assert pc.apply_press_options(a, _args()) is None
    assert a.commands["twist"] is twist_before and "_press_record" not in a.__dict__
    assert cfg_diff(a, b) == []
    assert pc.press_record(_args()) == dict(settled_start_share=0.0, press_path="raw", phone_head_share=0.0)
    # the near flags at their defaults (given explicitly) change nothing either
    rewards_before = dict(a.rewards)
    assert pc.apply_press_options(a, _args("--near-press-share", "0", "--near-pose-sigma", "0.03", "0.10",
                                           "--near-pose-weight", "1.0")) is None
    assert a.commands["twist"] is twist_before and a.rewards == rewards_before and "near_pose" not in a.rewards
    assert cfg_diff(a, b) == []


def test_on_changes_only_the_twist_and_head_terms():
    a, b = sw.make_env_cfg("current", conditions="robot", **HH_ROBOT), sw.make_env_cfg("current", conditions="robot", **HH_ROBOT)
    rec = pc.apply_press_options(a, _args("--settled-start-share", "0.5", "--press-path", "deployed",
                                          "--phone-head-share", "0.3"))
    paths = {p for p, _ in cfg_diff(a, b)}
    assert paths and all(p.startswith(("commands['twist']", "commands['head_pose']")) for p in paths), paths
    t, t0 = a.commands["twist"], b.commands["twist"]
    assert type(t) is pc.PressVelocityCommandCfg
    for k, v in vars(t0).items():
        assert getattr(t, k) == v, k
    assert type(a.commands["head_pose"]) is pc.PhoneHeadPoseCommandCfg
    assert rec["press_path"] == "deployed" and rec["phone_head"]["share_of_settled"] == 0.3


def test_flag_checks():
    for bad in (("--press-path", "deployed"), ("--phone-head-share", "0.3"), ("--settled-start-share", "1.5"),
                ("--settled-start-max-wait", "5", "9"),
                ("--settled-start-share", "0.5", "--settled-start-max-wait", "8", "4")):
        with pytest.raises(SystemExit):
            pc.apply_press_options(sw.make_env_cfg("stock"), _args(*bad))


# --- 2. replay of recorded robot presses ---------------------------------------------------------------------------
def _brain():
    if not (BRAIN_DIR / "walk_brain.py").exists():
        pytest.skip(f"no robot brain at {BRAIN_DIR}")
    sys.path.insert(0, str(BRAIN_DIR))
    import walk_brain  # noqa: F401
    return walk_brain, _robot_smoother()


def _robot_smoother():
    """walk_wired.smooth_walk_cmd and CMD_ALPHA taken from the robot's source (the module itself needs pyserial)."""
    import ast
    src = (BRAIN_DIR / "walk_wired.py").read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "smooth_walk_cmd")
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "CMD_ALPHA" for t in n.targets))]
    assert len(keep) == 2, "walk_wired.py no longer defines CMD_ALPHA and smooth_walk_cmd at top level"
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "walk_wired.py", "exec"), ns)  # noqa: S102
    assert ns["CMD_ALPHA"] == 0.2
    return SimpleNamespace(smooth_walk_cmd=ns["smooth_walk_cmd"])


def _replay(path):
    wb, ww = _brain()
    rows = [json.loads(line) for line in open(path)]
    law = BrainTurnLaw(1, "cpu")
    ids = torch.tensor([0])
    cmd_s_robot = [0.0, 0.0, 0.0]
    t_turn = None
    out = []  # (phase, |dturn|, |dwz|, |dvx|)
    pressed = False
    for r in rows:
        if r.get("mode") != "walk":
            continue
        c = r.get("cmd") or {}
        want = torch.tensor([[float(c.get(k, 0) or 0) for k in ("vx", "vy", "vtheta")]])
        blind = (not r.get("imu_valid", True)) or float(r.get("imu_age") or 0.0) > wb.IMU_STALE_S
        if blind:
            law.cmd_s[ids] = 0.0
        else:
            law.smooth(ids, want)
        if ww is not None:
            cmd_s_robot = ww.smooth_walk_cmd(cmd_s_robot, c, blind)
        if r.get("turn") is None:  # the policy step did not run this tick (sample not fresh): the brain did not move
            continue
        now = float(r["t"])
        dt = 0.02 if t_turn is None else min(0.1, max(0.0, now - t_turn))
        t_turn = now
        law.trim[ids] = float(r.get("yaw_trim") or 0.0)
        law.spin_max[ids] = min(1.25, max(0.5, float(r.get("spin_max") or 1.25)))  # walk_brain.spin_boost clamp
        yaw = torch.tensor([wb.yaw_of(wb.body_quat(r["quat"]))], dtype=torch.float32)
        twist = law.law(ids, yaw, dt)[0]
        active = any(float(c.get(k, 0) or 0) for k in ("vx", "vy", "vtheta"))
        pressed = pressed or active
        phase = "press" if active else ("release" if pressed else "before")
        logged = float(r["turn"])
        moving = math.hypot(float(law.cmd_s[0, 0]), float(law.cmd_s[0, 1])) > 1e-3
        lim = 1.0 if moving else 1.25
        dvx = abs(float(twist[0]) - max(-0.4, min(0.4, cmd_s_robot[0]))) if ww is not None else float("nan")
        out.append((phase, abs(float(law.turn[0]) - logged), abs(float(twist[2]) - max(-lim, min(lim, logged))), dvx))
    return out


@pytest.mark.parametrize("name", ["v_cyzqzh/seq6_right_smax1.0.jsonl", "01dubguu/seq2_walk.jsonl"])
def test_replay_matches_the_logged_turn_input(name):
    p = SLICES / name
    if not p.exists():
        pytest.skip(f"no slice {p}")
    out = _replay(p)
    for phase in ("before", "press", "release"):
        sel = [o for o in out if o[0] == phase]
        if not sel:
            continue
        mt, mw, mv = (max(o[i] for o in sel) for i in (1, 2, 3))
        print(f"\n[replay {name} {phase}] ticks {len(sel)}  max |turn - logged| {mt:.4f}  max |wz - clip(logged)| "
              f"{mw:.4f}  max |vx - walk_wired EMA| {mv:.2e}")
        # residual (2026-11-24: 0.012 max at the first ticks of a turn press, mean 0.0002): the brain's own tick time
        # against the logged t, and the log's 3-decimal rounding
        assert mt < 0.015 and mw < 0.015, (phase, mt, mw)
        assert mv < 1e-6


# --- stub robot for the command term --------------------------------------------------------------------------------
def _stub_term(n, settled=1.0, path="raw", head=0.0, seed=0):
    torch.manual_seed(seed)
    cfg = sw.make_env_cfg("current", conditions="official")
    a = ["--settled-start-share", str(settled), "--press-path", path, "--phone-head-share", str(head)]
    pc.apply_press_options(cfg, _args(*a))
    data = SimpleNamespace(root_link_lin_vel_b=torch.zeros(n, 3), root_link_ang_vel_b=torch.zeros(n, 3),
                           heading_w=torch.zeros(n), root_link_pos_w=torch.zeros(n, 3),
                           root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1))
    robot = SimpleNamespace(data=data, write_root_state_to_sim=lambda *a, **k: None)
    terms = {}
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, scene={"robot": robot},
                          command_manager=SimpleNamespace(get_term=lambda name: terms[name]))
    twist = cfg.commands["twist"].build(env)
    terms["twist"] = twist
    hp = cfg.commands["head_pose"]
    if head > 0:
        hp.ranges = ((-1.1, 1.1), (-1.1, 1.1), (-1.4, 1.4), (-0.31, 0.31))  # today's final head ranges
    headt = hp.build(env)
    terms["head_pose"] = headt
    ids = torch.arange(n)
    twist.reset(ids)
    headt.reset(ids)
    return twist, headt, data


def _tick(twist, headt):
    twist.compute(0.02)
    headt.compute(0.02)


def test_no_press_while_not_quiet_and_exact_zero_before():
    n = 256
    twist, headt, data = _stub_term(n)
    # half the envs never quiet (angular speed above the threshold), the others quiet
    loud = torch.arange(n) < n // 2
    data.root_link_ang_vel_b[loud, 2] = pc.QUIET_ANG * 1.5
    started = torch.zeros(n, dtype=torch.bool)
    for k in range(int(3.9 / 0.02)):  # below the shortest max wait (4 s): only quiet can start a press
        before_phase = twist.phase.clone()
        before_q = twist.quiet_t.clone()
        _tick(twist, headt)
        new = (before_phase == pc.WAIT) & (twist.phase == pc.PRESS)
        # a press starts only after a continuous quiet dwell
        assert bool((before_q[new] + 0.02 >= twist.dwell[new] - 1e-6).all())
        started |= new
        wait = twist.phase == pc.WAIT
        assert torch.equal(twist.vel_command_b[wait], torch.zeros_like(twist.vel_command_b[wait]))  # exactly zero
    assert not started[loud].any(), "a press began on a robot that was not quiet"
    early = ~loud & (twist.dwell < 3.8)
    assert started[early].all(), "quiet robots press after their dwell"
    assert twist.press_stats()["settled_timeout_share"] == 0.0
    # a lin-speed violation also blocks (until the time limit)
    twist2, headt2, data2 = _stub_term(64)
    data2.root_link_lin_vel_b[:, 1] = pc.QUIET_LIN * 1.2
    for _ in range(190):
        _tick(twist2, headt2)
    assert int((twist2.phase == pc.PRESS).sum()) == 0


@pytest.mark.parametrize("quiet", [False, True])
def test_time_limit_presses_a_robot_that_never_gets_quiet(quiet):
    n = 256
    twist, headt, data = _stub_term(n)
    if not quiet:
        data.root_link_ang_vel_b[:, 0] = pc.QUIET_ANG * 2.0
    started = torch.zeros(n, dtype=torch.bool)
    for _ in range(int(8.1 / 0.02)):
        ph, zt = twist.phase.clone(), twist.zero_t.clone()
        _tick(twist, headt)
        new = (ph == pc.WAIT) & (twist.phase == pc.PRESS) & ~started
        if not quiet and new.any():  # by the limit: zero for the drawn max wait, never earlier than 4 s
            assert bool((zt[new] + 0.02 >= twist.max_wait[new] - 1e-6).all())
            assert float(twist.wait_t[new].min()) >= pc.MAX_WAIT_S[0] - 1e-6
        started |= new
    assert started.all(), "every settled env is pressed within the 8 s limit"
    st = twist.press_stats()
    print(f"\n[max wait, quiet={quiet}] " + ", ".join(f"{k} {v:.3f}" for k, v in st.items()))
    assert set(st) == set(pc.STAT_NAMES)
    assert st["settled_timeout_share"] == (0.0 if quiet else 1.0)
    lo, hi = (pc.DWELL_S if quiet else pc.MAX_WAIT_S)
    assert lo - 1e-6 <= st["settled_mean_wait_s"] <= hi + 0.05
    assert st["settled_presses_per_episode"] >= 1.0
    # an episode reset closes the episodes: presses per ended episode
    twist.reset_press_stats()
    twist.reset(torch.arange(n))
    assert twist._st_episodes == n  # noqa: SLF001
    assert twist.press_stats()["settled_presses_per_episode"] >= 1.0
    assert int(twist.press_count.sum()) == 0  # the new episodes start counting from zero
    assert pc.press_record(_args("--settled-start-share", "0.5"))["stats"]["names"] == list(pc.STAT_NAMES)


def test_press_shares_are_equal_and_release_is_exact_zero():
    n = 10_000
    twist, headt, data = _stub_term(n)
    ids = torch.arange(n)
    twist._draw_press(ids)  # noqa: SLF001
    w = twist.want
    kinds = dict(forward=(w[:, 0] == pc.PRESS_VX), back=(w[:, 0] < 0), left=(w[:, 2] > 0), right=(w[:, 2] < 0))
    shares = {k: float(v.float().mean()) for k, v in kinds.items()}
    print(f"\n[press shares over {n}] " + ", ".join(f"{k} {v:.4f}" for k, v in shares.items()))
    assert sum(int(v.sum()) for v in kinds.values()) == n
    # equal within 3 percentage points; 3 % relative (0.0075) is 1.7 binomial SD at 10 000 draws and fails by chance
    assert all(abs(v - 0.25) < 0.03 for v in shares.values()), shares
    assert set(w[kinds["left"], 2].unique().tolist()) == {0.5, 1.0}
    assert {round(v, 6) for v in w[kinds["back"], 0].unique().tolist()} == {-0.2, -0.4}
    assert (w[kinds["forward"] | kinds["back"], 2] == 0).all() and (w[kinds["left"] | kinds["right"], 0] == 0).all()
    assert float(twist.hold.min()) >= 2.0 and float(twist.hold.max()) <= 6.0
    # run a raw press to its end: the next tick is exactly zero
    t2, h2, _ = _stub_term(32)
    seen_release = False
    for _ in range(int(12 / 0.02)):
        ph = t2.phase.clone()
        _tick(t2, h2)
        rel = (ph == pc.PRESS) & (t2.phase == pc.WAIT)
        if rel.any():
            seen_release = True
            assert torch.equal(t2.vel_command_b[rel], torch.zeros_like(t2.vel_command_b[rel]))
    assert seen_release


def test_deployed_path_is_the_brain_law_and_decays_to_zero():
    twist, headt, data = _stub_term(64, path="deployed")
    ref = BrainTurnLaw(64, "cpu")
    ids = torch.arange(64)
    zero_to_press = 0
    for _ in range(int(14 / 0.02)):
        ph = twist.phase.clone()
        _tick(twist, headt)
        ref.trim[:] = twist.law.trim
        exp = ref.step(ids, twist.want, data.heading_w, 0.02)  # stub heading constant, so every age reads the same
        assert torch.allclose(twist.vel_command_b, exp, atol=1e-6)
        new = (ph == pc.WAIT) & (twist.phase == pc.PRESS)
        zero_to_press += int(new.sum())
    assert zero_to_press > 0
    # the first tick of a press is 0.2 of the request (the EMA), not a step
    t3, h3, _ = _stub_term(16, path="deployed")
    for _ in range(400):
        ph = t3.phase.clone()
        _tick(t3, h3)
        new = (ph == pc.WAIT) & (t3.phase == pc.PRESS)
        if new.any():
            w, c = t3.want[new], t3.vel_command_b[new]
            fwd = w[:, 0] != 0
            assert torch.allclose(c[fwd, 0], 0.2 * w[fwd, 0], atol=1e-6)
            spin = w[:, 2] != 0
            # brain: the held heading leads by vtheta dt, so turn = vtheta + 3 vtheta dt (the stub never turns)
            v = 0.2 * w[spin, 2]
            assert torch.allclose(c[spin, 2], v + 3.0 * v * 0.02, atol=1e-6)
            break
    else:
        raise AssertionError("no press began")


# --- 3. phone head --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", ["raw", "deployed"])
def test_phone_head_is_one_joint_within_the_clip(path):
    n = 2000
    twist, headt, data = _stub_term(n, head=0.3, path=path)
    for _ in range(60):  # 1.2 s: the EMA is within 1e-5 of the target
        _tick(twist, headt)
    hid = twist.is_head_env
    share = float(hid.float().mean())
    assert abs(share - 0.3) < 0.04, share
    cmd = headt.command
    nz = (cmd[hid] != 0).sum(dim=1)
    assert torch.equal(nz, torch.ones_like(nz)), "exactly one head command non-default"
    assert (cmd[hid][:, [0, 3]] == 0).all()
    lo, hi = pc._pitch_delta_range()  # noqa: SLF001
    p, y = cmd[hid][:, 1], cmd[hid][:, 2]
    tol = 1e-4 if path == "deployed" else 0.0
    pm, ym = p != 0, y != 0
    assert float(p[pm].min()) >= lo - 1e-6 and float(p[pm].max()) <= hi + 1e-6 and float(p[pm].abs().max()) <= 1.10
    assert float(p[pm].abs().min()) >= pc.PHONE_MIN_DELTA - tol
    assert float(y[ym].abs().max()) <= pc.PHONE_YAW_MAX + 1e-6 and float(y[ym].abs().min()) >= pc.PHONE_MIN_DELTA - tol
    assert 0.4 < float(pm.float().mean()) < 0.6
    # the other envs keep today's four-way uniform draw
    other = cmd[~hid]
    assert float((other != 0).sum(dim=1).float().mean()) > 3.9
    print(f"\n[phone head {path}] share {share:.3f}, pitch delta [{float(p[pm].min()):.3f}, {float(p[pm].max()):.3f}], "
          f"yaw |delta| [{float(y[ym].abs().min()):.3f}, {float(y[ym].abs().max()):.3f}]")


def test_press_starts_at_least_one_second_after_the_head_was_set():
    twist, headt, data = _stub_term(256, head=1.0)
    starts = 0
    for _ in range(int(25 / 0.02)):
        ph = twist.phase.clone()
        _tick(twist, headt)
        new = (ph == pc.WAIT) & (twist.phase == pc.PRESS)
        if new.any():
            starts += int(new.sum())
            assert bool((twist.wait_t[new] - twist.head_set_t[new] >= pc.HEAD_LEAD_S - 1e-6).all())
            assert bool(twist.head_set[new].all())
    assert starts > 256


# --- 4. slots and signs on a built env ------------------------------------------------------------------------------
def test_slots_and_signs_in_the_actor_inputs():
    from mjlab.envs import ManagerBasedRlEnv
    cfg = sw.make_env_cfg("current", conditions="official")
    pc.apply_press_options(cfg, _args("--settled-start-share", "1.0", "--press-path", "deployed",
                                      "--phone-head-share", "1.0"))
    cfg.scene.num_envs = 4
    cfg.seed = 3
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        om = env.observation_manager
        names = om.active_terms["actor"]
        dims = om.group_obs_term_dim["actor"]
        start = {}
        k = 0
        for nm, d in zip(names, dims):
            start[nm] = (k, k + int(math.prod(d)))
            k += int(math.prod(d))
        assert start["command"] == (48, 51) and start["head_command"] == (51, 55), start
        twist = env.command_manager.get_term("twist")
        headt = env.command_manager.get_term("head_pose")
        # head joint order of the head command = walk_brain HEAD_JOINTS
        robot = env.scene["robot"]
        from mjlab_microduck.tasks.mdp import _NECK_JOINT_PATTERNS
        _, jn = robot.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
        assert [j.split("/")[-1] for j in jn] == ["neck_pitch", "head_pitch", "head_yaw", "head_roll"], jn
        env.reset()
        # force a left turn in place on env 0 and a right turn on env 1, from a quiet stand
        twist.phase[:2] = pc.PRESS
        twist.want[:2] = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, -0.5]])
        twist.hold[:2] = 10.0
        twist.press_t[:2] = 0.0
        act = env.action_manager.get_term("joint_pos").action_dim
        for _ in range(10):
            obs, *_ = env.step(torch.zeros(4, act))
        a = obs["actor"] if isinstance(obs, dict) else obs
        assert torch.allclose(a[:, 48:51], twist.command, atol=1e-6)
        assert torch.allclose(a[:, 51:55], headt.command, atol=1e-6)
        assert float(a[0, 50]) > 0.0 and float(a[1, 50]) < 0.0, a[:2, 48:51]  # left = +wz, as the brain's vtheta
        # head: the delta the actor sees = (target absolute - default), the brain's head_target
        h = headt.command
        assert ((h != 0).sum(dim=1) <= 1).all()
        print(f"\n[slots] twist rows {a[:2, 48:51].tolist()}  head rows {a[:2, 51:55].tolist()}")
    finally:
        env.close()


def test_kaggle_push_accepts_the_press_flags():
    """kaggle_job.py push scratch checks flags against scratch_worker.py; the press flags come from this module."""
    import kaggle_job as kj
    ap = argparse.ArgumentParser()
    pc.add_press_arguments(ap)
    press_flags = sorted({s for a in ap._actions for s in a.option_strings if s.startswith("--") and s != "--help"})
    assert press_flags == ["--near-back", "--near-pose-sigma", "--near-pose-weight", "--near-press-share", "--phone-head-share",
                           "--press-path", "--settled-start-max-wait", "--settled-start-share"]
    args = kj.worker_args("scratch", "bw-s3-x", ["--model", "current", "--seed", "1", "--settled-start-share", "0.5",
                                                  "--press-path", "deployed", "--phone-head-share", "0.3",
                                                  "--settled-start-max-wait", "4", "8"])
    assert kj.flag_value(args, "--press-path") == "deployed"
    with pytest.raises(SystemExit):
        kj.worker_args("scratch", "x", ["--model", "current", "--settled-start-bogus", "1"])
