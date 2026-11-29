"""Walkers through the robot's brain (cmu/mac/brain_sim_check.py, 918 g body, robot conditions) on floors of different
friction: stand only, and 1.0 / 1.3 s bursts at 0.25 m/s with 4 s at zero command after (the fall after the stop on
Ryan's wooden floor). Each policy runs in both the walk61 and stand61 slots. SIM ONLY.

    uv run --no-sync --with pyserial python cmu/step/floor_eval.py --policy rcn030=cmu/step/models/rcn030_w918.onnx \
        --policy b2=cmu/whole/runtime-overlay/models-bw-s2c/bw-s2c-b2.onnx --out cmu/step/results/floor/r8.json

Falls are split by when they happen: before the walk (the open-loop Fixed stand tips on about 5 of 20 seeds for every
walker, 2026-11-28: a start-state artefact, not the policy), while walking, or after stopping.
"""
import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MAC = ROOT / "cmu/mac"
OVERLAY = ROOT / "cmu/whole/runtime-overlay/models"
CASES = {"stand 7 s": ["--walk-s", "0.0", "--after-walk", "5"], "burst 1.0 s": ["--walk-s", "1.0", "--after-walk", "4"],
         "burst 1.3 s": ["--walk-s", "1.3", "--after-walk", "4"]}
WALK_AT = 2.0


def models_dir(onnx, root):
    d = Path(root)
    d.mkdir(parents=True)
    for f in OVERLAY.glob("*.onnx"):
        shutil.copy(f.resolve(), d / f.name)
    for slot in ("walk61", "stand61"):
        shutil.copy(onnx, d / f"{slot}.onnx")
    return d


def one(job):
    name, models, mu, case, seed = job
    cmd = [sys.executable, "brain_sim_check.py", "--model", "asbuilt", "--manifest", "current", "--volt", "7.0",
           "--drop", "0.04", "--wired-guards", "--imu-pitch", "4", "--servo-noise", "1", "--models", str(models),
           "--stand-s", "1.0", "--walk-at", str(WALK_AT), "--vx", "0.25", "--floor-mu", str(mu), "--seed", str(seed)]
    p = subprocess.run(cmd + CASES[case], cwd=MAC, capture_output=True, text=True)
    line = next((ln for ln in p.stdout.splitlines()[::-1] if ln.startswith("{")), None)
    if line is None:
        return dict(policy=name, mu=mu, case=case, seed=seed, error=(p.stderr or p.stdout)[-300:])
    r = json.loads(line)
    f, wl = r.get("fell_at"), float(CASES[case][1])
    when = None if f is None else "before" if f < WALK_AT else "walking" if f < WALK_AT + wl + 0.2 else "after"
    return dict(policy=name, mu=mu, case=case, seed=seed, fell=f is not None, when=when, dir=r.get("fall_dir"),
                guard=r.get("guard_why"), dist_cm=round(100 * (r.get("dist_x") or 0), 1), max_tilt=r.get("max_tilt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", required=True, help="name=path.onnx (repeatable)")
    ap.add_argument("--mu", default="1.0,0.5,0.3,0.2,0.15")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 6))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mus = [float(x) for x in a.mu.split(",")]
    with tempfile.TemporaryDirectory() as tmp:
        pols = {n: models_dir(p, Path(tmp) / n) for n, p in (s.split("=", 1) for s in a.policy)}
        jobs = [(n, d, mu, c, s) for n, d in pols.items() for mu in mus for c in CASES for s in range(a.seeds)]
        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, jobs))
    ok = [r for r in rows if "error" not in r]
    summ = []
    print(f"{'policy':<16}{'mu':>5} {'case':<12} falls (before/walking/after)  dist p10/50/90 cm (upright runs)")
    for n in pols:
        for mu in mus:
            for c in CASES:
                g = [r for r in ok if r["policy"] == n and r["mu"] == mu and r["case"] == c]
                w = collections.Counter(r["when"] for r in g if r["fell"])
                dist = np.percentile([r["dist_cm"] for r in g if not r["fell"]] or [0.0], [10, 50, 90]).round(1).tolist()
                summ.append(dict(policy=n, mu=mu, case=c, n=len(g), before=w["before"], walking=w["walking"],
                                 after=w["after"], dist_cm_p10_50_90=dist))
                print(f"{n:<16}{mu:5.2f} {c:<12} {sum(w.values()):2d}/{len(g)} ({w['before']}/{w['walking']}/{w['after']})"
                      f"{'':<14}{dist}")
    if len(ok) < len(rows):
        print(f"{len(rows) - len(ok)} runs errored")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(summary=summ, runs=rows), indent=1))


if __name__ == "__main__":
    main()
