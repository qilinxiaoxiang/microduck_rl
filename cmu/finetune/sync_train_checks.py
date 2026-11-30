#!/usr/bin/env python3
"""Keep src/mjlab_microduck/train_checks.py and tests/test_train_checks.py byte-identical in every worktree.

The canonical copy is this checkout (microduck_rl, branch main). The job scripts of the other worktrees
(microduck_rl-walkstep t2_train.sh, microduck_rl-e2e e1_train.sh, microduck_rl-pick918 q2_train.sh) call their own
copy by path, because each AWS pack ships one worktree.

  python3 cmu/finetune/sync_train_checks.py --check   # sha256 of every copy; exit 1 on any difference or missing copy
  python3 cmu/finetune/sync_train_checks.py --write   # copy the canonical files over the worktree copies, then check
Edit only the canonical file, run --write, then commit in each worktree.
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ("src/mjlab_microduck/train_checks.py", "tests/test_train_checks.py")
WORKTREES = ("microduck_rl-walkstep", "microduck_rl-e2e", "microduck_rl-pick918")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else "missing"


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    a = ap.parse_args()
    bad = 0
    for f in FILES:
        src = ROOT / f
        want = sha(src)
        print(f"{f}: canonical {want}")
        for w in WORKTREES:
            dst = ROOT.parent / w / f
            if a.write and dst.parent.is_dir():
                shutil.copyfile(src, dst)
            got = sha(dst)
            ok = got == want
            bad += not ok
            print(f"  {w}: {got} {'same' if ok else 'DIFFERENT'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
