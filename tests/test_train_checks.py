"""train_checks.py (src/mjlab_microduck): patience plateau rule and first-iteration self-check. Stdlib only, CPU.
Byte-identical in every worktree (cmu/finetune/sync_train_checks.py)."""
import importlib.util
import math
import random
from pathlib import Path

_P = Path(__file__).resolve().parents[1] / "src/mjlab_microduck/train_checks.py"
_s = importlib.util.spec_from_file_location("train_checks", _P)
tc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(tc)


def _block(it, total, envs=2048, progress=None, fell=None, timeout=None, vloss=1.0, std=0.5, of=1500):
    lines = [f"\x1b[1m Learning iteration {it}/{of} \x1b[0m", "",
             f"                            Total steps: {(it + 1) * envs * 24} ",
             f"                        Mean value loss: {vloss}",
             f"                        Mean action std: {std}"]
    if progress is not None:
        lines.append(f"           Episode_Reward/step_progress: {progress:.4f}")
    if fell is not None:
        lines.append(f"           Episode_Termination/time_out: {timeout:.4f}")
        lines.append(f"          Episode_Termination/fell_over: {fell:.4f}")
    lines.append("                         Iteration time: 3.17s")
    return "\n".join(lines)


def _log(values, fall=None, header=True, **kw):
    out = []
    if header:
        out += ["| Active Action Terms (shape: 14) |", "| Active Observation Terms in Group: 'actor' (shape: (61,)) |",
                "| Active Observation Terms in Group: 'critic' (shape: (76,)) |"]
    for i, v in enumerate(values):
        f = fall[i] if fall else None
        out.append(_block(i, 0, progress=v, fell=f, timeout=None if f is None else 1.0 - f, **kw))
    return "\n".join(out)


M = [tc.parse_metric("Episode_Reward/step_progress:max:0.01:0.25")]


def test_flat_noisy_curve_stops_after_warmup_plus_patience():
    rnd = random.Random(0)
    vals = [0.10 + rnd.gauss(0, 0.01) for _ in range(1500)]
    d = tc.replay(tc.log_blocks(_log(vals)), M)[0]
    assert d["stop"] == "plateau"
    # earliest possible: first full window at 49, plus 300 patience -> about 349
    assert 349 <= d["iteration"] <= 450, d["iteration"]


def test_rising_curve_never_stops():
    vals = [0.0005 * i for i in range(1500)]
    d = tc.replay(tc.log_blocks(_log(vals)), M)[0]
    assert d["stop"] is None


def test_rise_then_flat_stops_patience_after_the_peak():
    vals = [min(0.0005 * i, 0.3) for i in range(1500)]   # flat from 600
    d = tc.replay(tc.log_blocks(_log(vals)), M)[0]
    assert d["stop"] == "plateau"
    # the smoothed best keeps rising until about 649; min_delta 0.01 = 20 iterations of rise -> stop near 600 + 300
    assert 850 <= d["iteration"] <= 960, d["iteration"]


def test_warmup_holds_the_stop():
    vals = [0.1] * 1500
    d = tc.replay(tc.log_blocks(_log(vals)), M, warmup=800)[0]
    assert d["stop"] == "plateau" and d["iteration"] >= 800


def test_two_metrics_one_improving_keeps_running():
    n = 1000
    prog = [0.1] * n                                   # flat
    fall = [max(0.05, 0.6 - 0.0005 * i) for i in range(n)]  # still falling to iteration 1000
    ms = M + [tc.parse_metric("fall_share:min:0.01:0.25")]
    d = tc.replay(tc.log_blocks(_log(prog, fall=fall)), ms)[0]
    assert d["stop"] is None


def test_diverged_metric_stops():
    vals = [0.1] * 60 + [-0.3] * 600                   # worse than start by 0.4 > margin 0.25
    d = tc.replay(tc.log_blocks(_log(vals)), M, warmup=10_000)[0]
    assert d["stop"] == "diverged"


def test_nonfinite_loss_stops():
    text = _log([0.1] * 10, vloss="nan")
    d = tc.plateau_decision(tc.log_blocks(text), M)
    assert d["stop"] == "diverged" and "non-finite" in d["reason"]


def test_nan_metric_values_are_skipped():
    vals = [float("nan") if i % 3 else 0.0005 * i for i in range(900)]
    text = _log([v if not math.isnan(v) else 0.0 for v in vals]).replace("step_progress: 0.0000", "step_progress: nan")
    d = tc.replay(tc.log_blocks(text), M)[0]
    assert d["stop"] is None


def test_fall_share_is_ratio_of_window_sums():
    fall = [0.3] * 60
    b = tc.log_blocks(_log([0.1] * 60, fall=fall))
    s = tc.smoothed(b, "fall_share", 50)
    assert abs(s[-1][1] - 0.3) < 1e-9 and s[0][0] == 49


def test_jsonl_rows(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text("".join(f'{{"iter": {6000 + 50 * k}, "small_disp_ratio": {0.15 - 0.002 * (k % 2)}, '
                         f'"fall_share": NaN}}\n' for k in range(7)))
    rows = tc.jsonl_rows(p)
    d = tc.replay(rows, [tc.parse_metric("small_disp_ratio:max:0.01")])[0]
    assert d["stop"] == "plateau" and d["iteration"] == 6300


def test_first_iter_pass_and_fail():
    good = _log([0.1, 0.1])
    r = tc.first_iter_check(good, envs=2048, actor_obs=61, critic_obs=76, actions=14)
    assert r["ok"] and r["widths"] == {"actor_obs": 61, "critic_obs": 76, "actions": 14}
    bad = good.replace("Total steps: 49152 ", "Total steps: 24 ").replace("Mean value loss: 1.0", "Mean value loss: nan", 1)
    r = tc.first_iter_check(bad, envs=2048, actor_obs=61)
    assert r["ok"] is False and "Total steps 24 != 2048" in r["reason"] and "Mean value loss nan" in r["reason"]
    r = tc.first_iter_check(good, envs=2048, actor_obs=62)
    assert r["ok"] is False and "actor_obs 61 != expected 62" in r["reason"]
    assert tc.first_iter_check("Learning iteration 0/40\n Total steps: 24", envs=1)["ok"] is None  # incomplete


def test_first_iter_values_for_workers():
    assert tc.first_iter_values(2048, 2048, 24, losses={"value_function": 1.2}, action_std=0.5) is None
    why = tc.first_iter_values(1, 2048, 24, losses={"value_function": float("nan")}, action_std=0.5)
    assert "1 envs x 24 = 24 != 2048 x 24" in why and "value_function nan" in why


def test_cli_exit_codes(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(_log([0.1] * 400))
    assert tc.main(["plateau", "--log", str(log), "--metric", "Episode_Reward/step_progress:max:0.01"]) == 10
    log.write_text(_log([0.001 * i for i in range(400)]))
    assert tc.main(["plateau", "--log", str(log), "--metric", "Episode_Reward/step_progress:max:0.01"]) == 0
    assert tc.main(["first-iter", "--log", str(log), "--envs", "2048"]) == 0
    assert tc.main(["first-iter", "--log", str(log), "--envs", "1"]) == 12


def test_missing_metrics_cannot_trigger_divergence():
    metric = [tc.parse_metric("score:max:0.01:0.25")]
    rows = [dict(it=i, score=1.0) for i in range(60)]
    rows.append(dict(it=60, score=0.0))
    rows.extend(dict(it=i) for i in range(61, 360))
    for tail in ({}, {"score": 0.0}, {"score": float("nan")}):
        result = tc.plateau_decision(rows + [dict(it=360, **tail)], metric, smooth=1, warmup=10_000)
        assert result["stop"] is None, result


def test_missing_metrics_cannot_trigger_plateau():
    metric = [tc.parse_metric("score:max:0.01")]
    rows = [dict(it=i, score=1.0) for i in range(400)]
    rows[399].pop("score")
    result = tc.plateau_decision(rows, metric)
    assert result["stop"] is None, result
    rows[399]["score"] = 1.0
    rows[320].pop("score")
    result = tc.plateau_decision(rows, metric)
    assert result["stop"] is None, result


def test_regular_sparse_cadence_can_diverge():
    metric = [tc.parse_metric("score:max:0.01:0.25")]
    rows = [dict(it=50 * i, score=1.0 if i < 2 else 0.0) for i in range(9)]
    result = tc.plateau_decision(rows, metric, smooth=1, warmup=10_000)
    assert result["stop"] == "diverged", result
