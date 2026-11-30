"""cmu_small_step.py (battery-walk N2): formulas, defaults-off and the in-job stop. CPU, tiny tensors."""
import argparse
import math
from types import SimpleNamespace

import pytest
import torch

from mjlab_microduck.tasks import cmu_small_step as ss
from mjlab_microduck.tasks import cmu_press_commands as pc


def _args(**kw):
    ap = argparse.ArgumentParser()
    ss.add_small_step_arguments(ap)
    a = ap.parse_args([])
    a.init_checkpoint = None
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_defaults_leave_cfg_unchanged():
    a = _args()
    cfg = SimpleNamespace(rewards={"track_linear_velocity": object()})
    before = dict(cfg.rewards)
    assert ss.apply_small_step_options(cfg, a) is None
    assert cfg.rewards == before


def test_v1_kernel_is_stock_without_off_axis():
    c = torch.tensor([[0.10, 0.0]])
    assert float(ss.kernel_lin("v1", c, torch.zeros(1, 2))) == pytest.approx(math.exp(-0.01 / 0.1))
    assert float(ss.kernel_lin("v1", c, c)) == pytest.approx(1.0)


def test_v2_standing_pays_little_at_small_commands_and_full_when_following():
    for cv in (0.05, 0.10, 0.20, 0.30):
        c = torch.tensor([[cv, 0.0]])
        stand = float(ss.kernel_lin("v2", c, torch.zeros(1, 2)))
        assert stand <= 0.30, (cv, stand)
        assert float(ss.kernel_lin("v2", c, c)) == pytest.approx(1.0)
    # slope from a stand is positive
    c = torch.tensor([[0.10, 0.0]])
    assert float(ss.kernel_lin("v2", c, 0.1 * c)) > float(ss.kernel_lin("v2", c, torch.zeros(1, 2)))
    # zero command: any drift is punished, standing pays 1
    z = torch.zeros(1, 2)
    assert float(ss.kernel_lin("v2", z, z)) == pytest.approx(1.0)
    assert float(ss.kernel_lin("v2", z, torch.tensor([[0.02, 0.0]]))) < 0.2


def test_v2_angular():
    c = torch.tensor([0.30])
    assert float(ss.kernel_ang("v2", c, torch.zeros(1))) < 0.30
    assert float(ss.kernel_ang("v2", c, c)) == pytest.approx(1.0)


def test_progress_value():
    cmd = torch.tensor([[0.10, 0.0, 0.0], [0.0, 0.0, 0.30], [0.0, 0.0, 0.0], [0.10, 0.0, 0.0], [0.10, 0.0, 0.0]])
    v = torch.tensor([[0.05, 0.0], [0.0, 0.0], [0.05, 0.0], [-0.05, 0.0], [0.25, 0.0]])
    w = torch.tensor([0.0, 0.15, 0.0, 0.0, 0.0])
    p = ss.progress_value(cmd, v, w)
    assert p.tolist() == pytest.approx([0.5, 0.5, 0.0, 0.0, 1.0 - 0.5 * 1.0])


def test_small_mask_and_ema():
    cmd = torch.tensor([[0.02, 0, 0], [0.10, 0, 0], [0.30, 0, 0], [0, 0, 0.15]])
    assert ss.small_mask(cmd).tolist() == [False, True, False, True]
    prev = torch.zeros(2, 2)
    x = torch.ones(2, 2)
    out = ss.ema_step(prev, x, 0.08, torch.tensor([False, True]))
    assert out[0].tolist() == pytest.approx([0.08, 0.08]) and out[1].tolist() == [1.0, 1.0]


def test_air_small_scales_only_small_commands():
    def base(env, **p):
        return torch.ones(3)
    env = SimpleNamespace(command_manager=SimpleNamespace(
        get_command=lambda n: torch.tensor([[0.10, 0, 0], [0.30, 0, 0], [0.0, 0, 0]])))
    r = ss.make_air_small(base)(env, command_name="twist")
    assert r.tolist() == pytest.approx([1.5, 1.0, 1.0])


def test_reset_action_std():
    pol = torch.nn.Module()
    pol.distribution = torch.nn.Module()
    pol.distribution.std_param = torch.nn.Parameter(torch.full((14,), 0.21))
    rec = ss.reset_action_std(pol, 0.5)
    assert rec["before"] == pytest.approx(0.21) and float(pol.distribution.std_param.mean()) == pytest.approx(0.5)
    pol2 = torch.nn.Module()
    pol2.log_std_param = torch.nn.Parameter(torch.full((3,), math.log(0.2)))
    ss.reset_action_std(pol2, 1.0)
    assert float(pol2.log_std_param.exp().mean()) == pytest.approx(1.0)


def test_step_stop_reason():
    a = _args(step_stop_iter=300, step_stop_ratio=0.2, fall_stop_share=0.30)
    assert ss.step_stop_reason(a, 300, dict(small_disp_ratio=0.1, fall_share=0.0))
    assert ss.step_stop_reason(a, 300, dict(small_disp_ratio=0.5, fall_share=0.0)) is None
    assert ss.step_stop_reason(a, 250, dict(small_disp_ratio=0.1, fall_share=0.0)) is None
    # 3c8d72ae: with a step-stop iteration set, the fall stop is read from that iteration on
    assert ss.step_stop_reason(a, 50, dict(small_disp_ratio=0.9, fall_share=0.4)) is None
    assert ss.step_stop_reason(a, 350, dict(small_disp_ratio=0.9, fall_share=0.4))
    assert ss.step_stop_reason(a, 300, dict(small_disp_ratio=float("nan"), fall_share=0.0))


def test_step_patience_is_off_by_default_and_leaves_old_flags_alone():
    a = _args(step_stop_iter=300, step_stop_ratio=0.2, fall_stop_share=0.30)
    assert a.step_patience == 0 and ss.step_plateau_decision(a, [dict(iter=6000, small_disp_ratio=0.1)]) is None
    assert ss.step_stop_reason(a, 300, dict(small_disp_ratio=0.1, fall_share=0.0))  # unchanged


def test_step_patience_bw_n2_v1_rows():
    # bw-n2-v1 metrics.jsonl (mac-mini:~/code/microduck-train-aws/bw-n2-v1/out/runs/bw-n2-v1, 2026-11-28)
    ratios = [0.1554, 0.1513, 0.12, 0.1448, 0.1331, 0.142, 0.1381]
    rows = [dict(iter=6000 + 50 * k, small_disp_ratio=r) for k, r in enumerate(ratios)]
    a = _args(step_patience=150, step_patience_warmup=150)
    stops = [k for k in range(1, 8) if (ss.step_plateau_decision(a, rows[:k]) or {}).get("stop")]
    assert stops and rows[stops[0] - 1]["iter"] == 6150
    rising = [dict(iter=6000 + 50 * k, small_disp_ratio=0.15 + 0.03 * k) for k in range(20)]
    assert all(not ss.step_plateau_decision(a, rising[:k])["stop"] for k in range(1, 21))


def test_check_args():
    with pytest.raises(SystemExit):
        ss.check_small_step_args(_args(reset_action_std=0.5))  # needs --init-checkpoint
    with pytest.raises(SystemExit):
        ss.check_small_step_args(_args(track_avg_tau=0.5))  # needs a variant
    ss.check_small_step_args(_args(track_variant="v2", track_avg_tau=0.5))


def test_variant_table():
    assert set(ss.KERNEL_OF) == set(ss.VARIANTS) - {"stock"}
    assert ss.KERNEL_OF["v5"] == "v2" and ss.KERNEL_OF["v3"] == "v1"
    c, v = torch.tensor([[0.10, 0.0]]), torch.tensor([[0.04, 0.0]])
    assert float(ss.kernel_lin("v5", c, v)) == pytest.approx(float(ss.kernel_lin("v2", c, v)))
    w = torch.tensor([0.30])
    assert float(ss.kernel_ang("v5", w, torch.zeros(1))) == pytest.approx(float(ss.kernel_ang("v2", w, torch.zeros(1))))


def _fake_cfg(monkeypatch):
    import sys
    import types

    class RewardTermCfg(SimpleNamespace):
        pass
    mod = types.ModuleType("mjlab.managers")
    mod.RewardTermCfg = RewardTermCfg
    monkeypatch.setitem(sys.modules, "mjlab", types.ModuleType("mjlab"))
    monkeypatch.setitem(sys.modules, "mjlab.managers", mod)
    return SimpleNamespace(rewards={"track_linear_velocity": SimpleNamespace(weight=2.0),
                                    "track_angular_velocity": SimpleNamespace(weight=2.0),
                                    "air_time": SimpleNamespace(func=lambda env, **p: None, weight=3.0)})


@pytest.mark.parametrize("variant,pw,kernel", [("v3", None, "v1"), ("v3", 4.0, "v1"), ("v5", None, "v2"),
                                               ("v5", 3.0, "v2")])
def test_progress_variants_record(monkeypatch, variant, pw, kernel):
    cfg = _fake_cfg(monkeypatch)
    a = _args(track_variant=variant) if pw is None else _args(track_variant=variant, progress_weight=pw)
    rec = ss.apply_small_step_options(cfg, a)
    want = ss.PROGRESS_WEIGHT if pw is None else pw
    assert rec["kernel"] == kernel and cfg.rewards["track_linear_velocity"].params["variant"] == kernel
    assert cfg.rewards["small_progress"].weight == want
    assert rec["progress"] == dict(weight=want, overshoot_at=ss.OVERSHOOT_AT, overshoot_cost=ss.OVERSHOOT_COST)
    assert "air_time_small" not in rec


def test_v3_default_is_n2_config(monkeypatch):
    """v3 without --progress-weight is the N2 config: weight 2.0, record unchanged."""
    cfg = _fake_cfg(monkeypatch)
    rec = ss.apply_small_step_options(cfg, _args(track_variant="v3"))
    assert rec == dict(variant="v3", kernel="v1", tau_s=0.25, weights=[2.0, 2.0], decoupled_off_axis=True,
                       progress=dict(weight=2.0, overshoot_at=1.5, overshoot_cost=0.5))


def test_no_progress_term_outside_v3_v5(monkeypatch):
    for v in ("v1", "v2", "v4"):
        cfg = _fake_cfg(monkeypatch)
        rec = ss.apply_small_step_options(cfg, _args(track_variant=v))
        assert "small_progress" not in cfg.rewards and "progress" not in rec


def test_progress_weight_checks():
    with pytest.raises(SystemExit):
        ss.check_small_step_args(_args(track_variant="v2", progress_weight=4.0))
    with pytest.raises(SystemExit):
        ss.check_small_step_args(_args(progress_weight=4.0))  # stock
    with pytest.raises(SystemExit):
        ss.check_small_step_args(_args(track_variant="v3", progress_weight=0.0))
    ss.check_small_step_args(_args(track_variant="v3", progress_weight=4.0))
    ss.check_small_step_args(_args(track_variant="v5"))


def test_near_back_kind():
    torch.manual_seed(0)
    want, kind = pc.draw_near_twist(6000, "cpu", back=True)
    vx = want[:, 0]
    back = (vx < 0).float().sum() / (vx != 0).float().sum()
    assert 0.4 <= float(back) <= 0.6
    assert float(vx.abs().max()) <= 0.15 + 1e-6 and float(vx[vx != 0].abs().min()) >= 0.04 - 1e-6
    assert int(((want != 0).sum(dim=1) == 1).sum()) == 6000
    want0, _ = pc.draw_near_twist(3000, "cpu")
    assert float(want0[:, 0].min()) >= 0.0  # default: no backward kind
