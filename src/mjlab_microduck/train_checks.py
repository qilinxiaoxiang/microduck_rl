#!/usr/bin/env python3
"""In-job checks shared by the CMU training job scripts (stdlib only; one file, identical in every worktree).

Canonical source: microduck_rl (branch main) src/mjlab_microduck/train_checks.py. The worktrees microduck_rl-walkstep,
-e2e and -pick918 carry byte-identical copies; `python3 cmu/finetune/sync_train_checks.py --check` (run from the
canonical checkout) compares their sha256, `--write` copies the canonical file over them. Job scripts call it by path
(python src/mjlab_microduck/train_checks.py ...) so no package import or torch is needed; the small-step worker
imports it as mjlab_microduck.train_checks.

1. plateau: early stopping by patience (the usual "no improvement for N iterations" rule), never a fixed level at a
   fixed iteration. Each --metric NAME:max|min[:MIN_DELTA[:DIVERGE_MARGIN]] is read per iteration and smoothed by a
   trailing mean over --smooth iterations (default 50). At newest iteration N, with at least --warmup iterations
   logged since the first one:
     before = best smoothed value at iterations <= N - PATIENCE
     recent = best smoothed value at iterations in (N - PATIENCE, N]
   a metric is stalled when recent has not improved on before by MIN_DELTA (max: recent < before + MIN_DELTA; min:
   recent > before - MIN_DELTA). The run stops (PLATEAU) only when EVERY metric is stalled: one metric still improving
   keeps it running. A stop requires fresh measurements through its patience window. Divergence guard (DIVERGED): the newest 3 iterations all have a non-finite 'Mean value loss', or a
   metric's smoothed value has stayed worse than its start (the first full smoothing window) by DIVERGE_MARGIN for
   PATIENCE consecutive iterations. Exit 0 = keep training, 10 = plateau, 11 = diverged. Missing values (nan, absent
   lines) are skipped; a smoothing window needs SMOOTH_MIN_FINITE finite values or that point is skipped.
   The job that calls it exports the newest save and writes heartbeat STOPPED_PLATEAU / STOPPED_DIVERGED.

   Metric names are rsl_rl log keys (Episode_Reward/step_progress, Curriculum/e2e/held_far, ...) or fall_share
   (Episode_Termination fell_over / (fell_over + time_out), summed over the smoothing window, as t1_hb.py does).
   --jsonl FILE --iter-key iter reads rows of a metrics.jsonl instead of a train.log.

2. first-iter: the first logged iteration must show the run that was asked for. Checks the first 'Learning iteration'
   block: Total steps == --envs x --steps (24), Mean value loss and Mean action std finite, and, where the log prints
   them, the actor / critic observation widths and the action width. Exit 0 = pass, 12 = fail (reason printed and
   written to --out), 3 = no complete first block yet (call again).

  python train_checks.py plateau --log train.log --metric Episode_Reward/step_progress:max:0.005 \
      --metric fall_share:min:0.01 --warmup 300 --patience 300 --out plateau.json
  python train_checks.py first-iter --log train.log --envs 2048 --steps 24 --actor-obs 61 --critic-obs 76 \
      --actions 14 --out first_iter.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ITER_RE = re.compile(r"Learning iteration (\d+)/(\d+)")
NUM = r"(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|-?nan|-?inf)"
SMOOTH_MIN_FINITE = 10
PLATEAU_EXIT, DIVERGED_EXIT, FIRST_ITER_FAIL_EXIT, NOT_YET_EXIT = 10, 11, 12, 3
NONFINITE_LOSS_RUN = 3
DEFAULT_WARMUP, DEFAULT_PATIENCE, DEFAULT_SMOOTH = 300, 300, 50


def _f(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return float("nan")


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


# --- reading --------------------------------------------------------------------------------------------------------
def log_blocks(text: str) -> list[dict]:
    """rsl_rl console log -> one dict per 'Learning iteration' block: {"it": n, "<key>": value, ...}. Every
    'Key: number' line inside a block is kept under its key (Episode_Reward/x, Mean value loss, Total steps, ...)."""
    out, cur = [], None
    line_re = re.compile(r"^\s*([A-Za-z_][\w/ .\-]*?):\s*" + NUM + r"(?:s)?\s*$")
    for x in ANSI.sub("", text).splitlines():
        if m := ITER_RE.search(x):
            cur = {"it": int(m.group(1)), "of": int(m.group(2))}
            out.append(cur)
        elif cur is not None and (m := line_re.match(x)):
            cur[m.group(1).strip()] = _f(m.group(2))
    return out


def read_text(path: Path) -> str:
    return path.read_text(errors="replace") if path.is_file() else ""


def jsonl_rows(path: Path, iter_key: str = "iter") -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line.replace("NaN", "null").replace("Infinity", "null"))
        if iter_key in d:
            d["it"] = int(d[iter_key])
            rows.append({k: (float("nan") if v is None else v) for k, v in d.items()})
    return rows


# --- smoothing ------------------------------------------------------------------------------------------------------
def smoothed(blocks: list[dict], name: str, window: int, min_finite: int = SMOOTH_MIN_FINITE) -> list[tuple[int, float]]:
    """[(iteration, trailing mean over iterations (it - window, it])] from the first iteration whose window is full
    (it - first >= window - 1), skipping windows with fewer than min_finite finite values (for sparse rows such as a
    50-iteration metrics.jsonl the requirement is the rows a window holds, here 1). fall_share uses
    sum(fell_over) / sum(fell_over + time_out) over the window."""
    its = [b["it"] for b in blocks]
    if not its:
        return []
    need = min(min_finite, _rows_per_window(its, window))
    full_from = its[0] + window - 1 if need > 1 else its[0]
    ratio = name == "fall_share" and not any("fall_share" in b for b in blocks)
    if ratio:
        vals = [(b["it"], (b.get("Episode_Termination/fell_over"), b.get("Episode_Termination/time_out")))
                for b in blocks]
        vals = [(it, p if finite(p[0]) and finite(p[1]) else None) for it, p in vals]
    else:
        vals = [(b["it"], b.get(name) if finite(b.get(name)) else None) for b in blocks]
    out, lo, n, s0, s1 = [], 0, 0, 0.0, 0.0
    for hi, (it, v) in enumerate(vals):
        if v is not None:
            n += 1
            s0 += v[0] if ratio else v
            s1 += v[1] if ratio else 0.0
        while vals[lo][0] <= it - window:
            w = vals[lo][1]
            if w is not None:
                n -= 1
                s0 -= w[0] if ratio else w
                s1 -= w[1] if ratio else 0.0
            lo += 1
        if it < full_from or n < need or v is None:
            continue
        if ratio:
            if s0 + s1 > 0:
                out.append((it, s0 / (s0 + s1)))
        else:
            out.append((it, s0 / n))
    return out


def _rows_per_window(its: list[int], window: int) -> int:
    """How many rows a full window holds at this logging cadence (1 for a 50-iteration metrics.jsonl)."""
    gaps = [b - a for a, b in zip(its, its[1:]) if b > a]
    return max(1, window // min(gaps)) if gaps else 1


# --- the rule -------------------------------------------------------------------------------------------------------
def parse_metric(spec: str) -> dict:
    parts = spec.split(":")
    if len(parts) < 2 or parts[1] not in ("max", "min"):
        raise SystemExit(f"--metric {spec!r}: NAME:max|min[:MIN_DELTA[:DIVERGE_MARGIN]]")
    return {"name": parts[0], "mode": parts[1], "min_delta": float(parts[2]) if len(parts) > 2 and parts[2] else 0.0,
            "diverge_margin": float(parts[3]) if len(parts) > 3 and parts[3] else None}


def metric_state(series: list[tuple[int, float]], m: dict, newest: int, patience: int, cadence: int) -> dict:
    sign = 1.0 if m["mode"] == "max" else -1.0
    before = [v for it, v in series if it <= newest - patience]
    recent_points = [(it, v) for it, v in series if newest - patience < it <= newest]
    recent = [v for _, v in recent_points]
    complete = (bool(recent_points) and recent_points[-1][0] == newest
                and recent_points[0][0] <= newest - patience + cadence
                and all(b[0] - a[0] <= cadence for a, b in zip(recent_points, recent_points[1:])))
    st = {"name": m["name"], "mode": m["mode"], "min_delta": m["min_delta"], "points": len(series),
          "now": round(series[-1][1], 5) if series else None, "start": round(series[0][1], 5) if series else None}
    if before and complete:
        bb = max(sign * v for v in before)
        br = max(sign * v for v in recent)
        st.update(best_before=round(sign * bb, 5), best_recent=round(sign * br, 5),
                  improvement=round(br - bb, 5), stalled=bool(br < bb + m["min_delta"]))
    else:
        st.update(best_before=None, best_recent=round(sign * max(sign * v for v in recent), 5) if recent else None,
                  improvement=None, stalled=False)
    st["diverged"] = False
    if m["diverge_margin"] is not None and series:
        start = series[0][1]
        bad_since = previous = None
        for it, v in series:
            if previous is not None and it - previous > cadence:
                bad_since = None
            previous = it
            worse = sign * (start - v) > m["diverge_margin"]
            bad_since = (bad_since if bad_since is not None else it) if worse else None
        st["worse_than_start_since"] = bad_since
        st["diverged"] = bool(previous == newest and bad_since is not None and newest - bad_since >= patience)
    return st


def plateau_decision(blocks: list[dict], metrics: list[dict], warmup: int = DEFAULT_WARMUP,
                     patience: int = DEFAULT_PATIENCE, smooth: int = DEFAULT_SMOOTH,
                     min_finite: int = SMOOTH_MIN_FINITE) -> dict:
    """The decision at the newest block: {"stop": None | "plateau" | "diverged", "reason", "iteration", "metrics"}."""
    if not blocks:
        return {"stop": None, "reason": "no iterations logged", "iteration": None, "metrics": []}
    newest, first = blocks[-1]["it"], blocks[0]["it"]
    rec = {"iteration": newest, "first_iteration": first, "warmup": warmup, "patience": patience, "smooth": smooth,
           "stop": None, "reason": None}
    losses = [b.get("Mean value loss") for b in blocks[-NONFINITE_LOSS_RUN:] if "Mean value loss" in b]
    if len(losses) == NONFINITE_LOSS_RUN and not any(finite(x) for x in losses):
        rec.update(stop="diverged", reason=f"Mean value loss non-finite for the last {NONFINITE_LOSS_RUN} iterations "
                                           f"(newest {newest})", metrics=[])
        return rec
    its = [b["it"] for b in blocks]
    cadence = min((b - a for a, b in zip(its, its[1:]) if b > a), default=1)
    states = [metric_state(smoothed(blocks, m["name"], smooth, min_finite), m, newest, patience, cadence)
              for m in metrics]
    rec["metrics"] = states
    div = [s for s in states if s["diverged"]]
    if div:
        rec.update(stop="diverged", reason="; ".join(
            f"{s['name']} worse than its start {s['start']} by more than its margin since iteration "
            f"{s['worse_than_start_since']} (now {s['now']})" for s in div))
        return rec
    if newest - first < warmup:
        rec["reason"] = f"warm-up: {newest - first} of {warmup} iterations"
        return rec
    if states and all(s["stalled"] for s in states):
        rec.update(stop="plateau", reason="; ".join(
            f"{s['name']} ({s['mode']}) best of the last {patience} iterations {s['best_recent']} vs best before "
            f"{s['best_before']} (needs {s['min_delta']} better)" for s in states))
    else:
        moving = [s["name"] for s in states if not s["stalled"]]
        rec["reason"] = f"improving or not yet comparable: {', '.join(moving)}"
    return rec


def replay(blocks: list[dict], metrics: list[dict], every: int = 1, **kw) -> list[dict]:
    """Decision after each block (every `every` blocks), as a job polling the log would see it; stops at the first
    stop. Returns the list of decisions with a stop, or the last decision if none."""
    for i in range(len(blocks)):
        if (i + 1) % every and i != len(blocks) - 1:
            continue
        d = plateau_decision(blocks[: i + 1], metrics, **kw)
        if d["stop"]:
            return [d]
    return [plateau_decision(blocks, metrics, **kw)]


# --- first-iteration self-check ------------------------------------------------------------------------------------
def first_iter_check(text: str, envs: int, steps: int = 24, actor_obs: int | None = None,
                     critic_obs: int | None = None, actions: int | None = None) -> dict:
    clean = ANSI.sub("", text)
    blocks = log_blocks(clean)
    # a block is complete once the next block starts or its 'Iteration time' line has been printed
    done = [b for i, b in enumerate(blocks) if i + 1 < len(blocks) or "Iteration time" in b]
    if not done:
        return {"ok": None, "reason": "no complete first iteration in the log yet"}
    b = done[0]
    fails = []
    want = envs * steps
    tot = b.get("Total steps")
    if not finite(tot) or int(tot) != want:
        fails.append(f"Total steps {tot if tot is None else int(tot)} != {envs} envs x {steps} steps = {want} "
                     f"(the run is not training on the environment count it was given)")
    for key in ("Mean value loss", "Mean action std"):
        v = b.get(key)
        if not finite(v):
            fails.append(f"{key} {v} is not finite")
    widths = {}
    if m := re.search(r"Observation Terms in Group: 'actor' \(shape: \((\d+),\)\)", clean):
        widths["actor_obs"] = int(m.group(1))
    if m := re.search(r"Observation Terms in Group: 'critic' \(shape: \((\d+),\)\)", clean):
        widths["critic_obs"] = int(m.group(1))
    if m := re.search(r"Active Action Terms \(shape: (\d+)\)", clean):
        widths["actions"] = int(m.group(1))
    for k, want_w in (("actor_obs", actor_obs), ("critic_obs", critic_obs), ("actions", actions)):
        if want_w is not None:
            got = widths.get(k)
            if got is None:
                fails.append(f"{k}: expected {want_w}, the log does not print it")
            elif got != want_w:
                fails.append(f"{k} {got} != expected {want_w}")
    return {"ok": not fails, "iteration": b["it"], "total_steps": tot, "expected_total_steps": want,
            "mean_value_loss": b.get("Mean value loss"), "mean_action_std": b.get("Mean action std"),
            "widths": widths, "reason": "; ".join(fails) if fails else "first iteration matches the requested run"}


def first_iter_values(num_envs: int, expected_envs: int, steps_per_env: int, expected_steps: int = 24,
                      losses: dict | None = None, action_std: float | None = None, actor_obs: int | None = None,
                      expected_actor_obs: int | None = None) -> str | None:
    """The same check for a worker that holds the runner (no log parsing): None = pass, else the reason."""
    fails = []
    if num_envs * steps_per_env != expected_envs * expected_steps:
        fails.append(f"steps per iteration {num_envs} envs x {steps_per_env} = {num_envs * steps_per_env} != "
                     f"{expected_envs} x {expected_steps} = {expected_envs * expected_steps}")
    for k, v in (losses or {}).items():
        if not finite(float(v)):
            fails.append(f"loss {k} {v} is not finite")
    if action_std is not None and not finite(float(action_std)):
        fails.append(f"action std {action_std} is not finite")
    if expected_actor_obs is not None and actor_obs != expected_actor_obs:
        fails.append(f"actor_obs {actor_obs} != expected {expected_actor_obs}")
    return "; ".join(fails) or None


# --- CLI ------------------------------------------------------------------------------------------------------------
def _write(out: str, rec: dict) -> None:
    if out:
        tmp = Path(out + ".tmp")
        tmp.write_text(json.dumps(rec, indent=1, default=str))
        tmp.replace(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plateau")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--log")
    src.add_argument("--jsonl")
    p.add_argument("--iter-key", default="iter")
    p.add_argument("--metric", action="append", required=True, help="NAME:max|min[:MIN_DELTA[:DIVERGE_MARGIN]]")
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    p.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    p.add_argument("--smooth", type=int, default=DEFAULT_SMOOTH)
    p.add_argument("--min-finite", type=int, default=SMOOTH_MIN_FINITE,
                   help="finite values a smoothing window needs (sparse metrics such as Curriculum/e2e/*: lower)")
    p.add_argument("--replay", action="store_true", help="evaluate after every iteration; report the first stop")
    p.add_argument("--out", default="")
    f = sub.add_parser("first-iter")
    f.add_argument("--log", required=True)
    f.add_argument("--envs", type=int, required=True)
    f.add_argument("--steps", type=int, default=24)
    f.add_argument("--actor-obs", type=int)
    f.add_argument("--critic-obs", type=int)
    f.add_argument("--actions", type=int)
    f.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "plateau":
        blocks = log_blocks(read_text(Path(a.log))) if a.log else jsonl_rows(Path(a.jsonl), a.iter_key)
        metrics = [parse_metric(s) for s in a.metric]
        kw = dict(warmup=a.warmup, patience=a.patience, smooth=a.smooth, min_finite=a.min_finite)
        rec = replay(blocks, metrics, **kw)[0] if a.replay else plateau_decision(blocks, metrics, **kw)
        _write(a.out, rec)
        print(json.dumps({k: rec.get(k) for k in ("iteration", "stop", "reason")}), flush=True)
        if rec["stop"] == "plateau":
            print(f"STOPPED_PLATEAU iteration {rec['iteration']}: {rec['reason']}", flush=True)
            return PLATEAU_EXIT
        if rec["stop"] == "diverged":
            print(f"STOPPED_DIVERGED iteration {rec['iteration']}: {rec['reason']}", flush=True)
            return DIVERGED_EXIT
        return 0
    rec = first_iter_check(read_text(Path(a.log)), a.envs, a.steps, a.actor_obs, a.critic_obs, a.actions)
    _write(a.out, rec)
    if rec["ok"] is None:
        return NOT_YET_EXIT
    print(("FIRST_ITER_OK " if rec["ok"] else "FIRST_ITER_FAILED ") + rec["reason"], flush=True)
    return 0 if rec["ok"] else FIRST_ITER_FAIL_EXIT


if __name__ == "__main__":
    sys.exit(main())
