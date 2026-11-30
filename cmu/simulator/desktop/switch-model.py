#!/usr/bin/env python3
"""Switch an installed walking bundle as a background job. No model files are copied."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ALIASES = {"s3": "bw-s3-wh2-skills", "tb2": "bw-tb2-a1-7499", "mixed": "bw-tb2a1-s3fwd", "michael": "step-s3-rj-s4-4496"}
JOBS = Path.home() / "Library/Logs/MicroDuck/model-switch"


def record(path, **data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def run(name, path):
    record(path, job=path.stem, state="running", selected=name, pid=os.getpid())
    code = base64.b64encode(Path(__file__).with_name("duck-command.py").read_bytes()).decode()
    remote = f"exec python3 -u -c 'import sys,base64;exec(base64.b64decode(sys.argv[1]))' {code}"
    client_id = "model-switch-" + path.stem
    req = {"op": "policy", "name": name, "client": {"id": client_id, "name": "Model switch"}}
    try:
        p = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "a7z", remote],
                           input=json.dumps(req) + "\n" + json.dumps({"op": "release", "id": client_id}) + "\n",
                           text=True, capture_output=True, timeout=48)
        replies = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
        if p.returncode or len(replies) < 2:
            raise RuntimeError(p.stderr.strip() or "A7Z returned no switch result")
        answer = replies[1]
        if not answer.get("ok"):
            raise RuntimeError(answer.get("error", "A7Z refused the switch"))
        record(path, job=path.stem, state="done", selected=name, loaded=answer.get("loaded"), verified=answer.get("verified"))
    except Exception as e:
        record(path, job=path.stem, state="failed", selected=name, error=str(e))
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="s3, tb2, mixed, michael, or status")
    parser.add_argument("job", nargs="?", help="job ID (status defaults to latest)")
    parser.add_argument("--worker", metavar="RECEIPT", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return run(args.model, Path(args.worker))
    if args.model == "status":
        if args.job and not args.job.isalnum():
            parser.error("invalid job ID")
        path = JOBS / (args.job + ".json") if args.job else max(JOBS.glob("*.json"), key=lambda p: p.stat().st_mtime, default=None)
        if path is None or not path.exists():
            parser.exit(1, "No matching model-switch job.\n")
        print(path.read_text(), end="")
        return int(json.loads(path.read_text()).get("state") == "failed")
    if args.model not in ALIASES or args.job:
        parser.error("choose s3, tb2, mixed or michael")
    JOBS.mkdir(mode=0o700, parents=True, exist_ok=True)
    job = time.strftime("%Y%m%d%H%M%S") + uuid.uuid4().hex[:6]
    path = JOBS / (job + ".json")
    record(path, job=job, selected=ALIASES[args.model], state="queued")
    subprocess.Popen([sys.executable, str(Path(__file__).resolve()), ALIASES[args.model], "--worker", str(path)],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    print(f"{job}  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
