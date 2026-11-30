"""Remote-control writer for robot-live.html: replaces walk_wired.py's control file on the A7Z, one JSON command per line.

Runs on the A7Z over one SSH session started by app/a7z-bridge.mjs (passed as base64 on the command line, nothing is
installed). Reads requests on stdin and answers each on stdout:

  {"n": 1, "op": "set", "cmd": {"mode": "walk", "vx": 0.25, "vy": 0, "vtheta": 0, "for_s": 0.6}}   write this command
  {"n": 2, "op": "merge", "patch": {"quack": "new"}}   add fields to the command in force ("new" = a fresh unique value);
                                                        its one-shot jaw keys are dropped (walk_wired acts on them once
                                                        per command: a repeated "jaw" cancels the quack, a repeated
                                                        "jaw_mark" would re-mark the calibration)
  {"n": 3, "op": "read"}                                return the command in force, plus `notes`: the brain's last
                                                        torque refusal, hardware error or IMU loss lines from its stdout,
                                                        and `supply`: the backpack the brain is told about
  {"n": 4, "op": "supply", "supply": "bench"}           which backpack is on: "bench" (charger pack, guard off) or
                                                        "battery" (2S pack, low-battery guard from the first sample);
                                                        written to ~/duck-supply, which ~/duck-run.sh passes to
                                                        walk_wired.py as --supply. A brain whose command is monitor or
                                                        off is restarted at once (torque stays as it is, the command
                                                        stays monitor); one that is driving reads the file within a
                                                        second through --supply-file ("restarted": false)
  {"n": 5, "op": "take", "client": {...}}               take the driver lease over; writes no command
  {"n": 6, "op": "driver"}                              who holds the lease and which backpack is set (every bridge
                                                        asks once a second)
  {"n": 7, "op": "release", "id": "..."}                that page closed: free the lease if it holds it
  {"n": 8, "op": "claim", "client": {...}}              take the lease only if nobody else is driving; writes no command
                                                        (a power-off from the page: it must not drop a duck someone
                                                        else is walking)

One driver at a time: the lease lives here, next to the control file, because every writer of that file comes through
this script and each bridge (the MacBook's app, the Mac mini's site) runs its own session of it; two pages writing the
file would interleave their commands (one holds forward every 0.3 s, the other turns) and the duck would follow neither.
A set, merge or supply carries the page's "client": {"id", "name"}. A page takes the lease with its first such request
when it is free, or when the holder sent nothing for IDLE_S or its page closed; another page's request is refused
("busy", with the holder and nothing written) until it takes over. A stop always passes and hands the lease to whoever
pressed it, so the old driver's next held-walk repeat is refused and the stop stays: {"mode": "monitor"},
{"mode": "off"}, or a zero-velocity walk marked "stop": true. An unmarked zero-velocity walk is closed-loop stand or a
head move, and needs the lease. Answers carry "driver": {"id", "name", "idle_s"} or null.

The pack is chosen, not guessed: walk_wired's --supply auto arms the guard once the servos read 7.2 V, and the charger
pack's rail reads 7.2 V idle (CURRENT-STATE power, 2026-10-31), so auto can take the charger for a battery.

A set or merge with "start": true first starts the brain when no walk_wired.py runs on the A7Z (duck-brain.service
starts one at boot; this covers a brain that was stopped or quit): ~/duck-run.sh app<MMDD-HHMMSS>, which writes {"mode": "monitor"} and starts walk_wired.py in monitor mode
with torque untouched, then waits until its tick log is fresh (START_S) and writes the command; the answer carries
"started". The bridge sends "start" only when no walk_wired.py runs on the Mac, whose brain owns the bus over USB.

Every write is atomic (temporary file, then rename), the way walk_wired.py itself rewrites the file, so the brain
never reads half a command. The file path is the cmd=PATH argument, else the --cmd that ~/duck-run.sh passes to
walk_wired.py, else walk_wired.py's default /tmp/duck_cmd.json. This process never touches the servo bus itself.
"""
import contextlib
import fcntl
import glob
import hashlib
import tempfile
import json
import os
import re
import subprocess
import sys
import time

ONE_SHOT = ("jaw", "jaw_mark", "jaw_torque")
RUN = os.path.expanduser("~/duck-run.sh")
LOGS = os.path.expanduser("~/duck-logs")
SUPPLY = os.path.expanduser("~/duck-supply")
SUPPLIES = ("bench", "battery")
IDLE_S = 20.0  # a holder quiet this long has let go; pages repeat a held walk every 0.3 s
START_S = 20.0  # walk_wired.py loads six policies and opens the bus; its first tick came 2 s after start on 2026-10-21
NOTE = re.compile(r"torque refused|HARDWARE ERROR|IMU LOST|IMU back|torque on|sit: STALLED")


def cmd_path():
    for a in sys.argv[1:]:
        if a.startswith("cmd="):
            return a[4:]
    try:
        with open(os.path.expanduser("~/duck-run.sh")) as f:
            m = re.search(r"--cmd\s+(\S+)", f.read())
    except OSError:
        m = None
    return m.group(1) if m else "/tmp/duck_cmd.json"


PATH = cmd_path()
LEASE = PATH + ".driver"


def read():
    try:
        with open(PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write(cmd):
    tmp = PATH + ".live.tmp"
    with open(tmp, "w") as f:
        json.dump(cmd, f)
    os.replace(tmp, PATH)


@contextlib.contextmanager
def lease_lock():
    """Across every writer session on this machine; flock ends with the process, so a dropped link cannot leave it held."""
    with open(LEASE + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def holder():
    """The lease record, or None when it is free or idle. Monotonic time: a clock step after boot cannot revive or end it;
    a record from before a reboot reads a negative age and counts as free."""
    try:
        with open(LEASE) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if 0 <= time.monotonic() - d["last"] <= IDLE_S else None


def view(d):
    return d and {"id": d["id"], "name": d["name"], "idle_s": round(time.monotonic() - d["last"])}


def driver():
    return view(holder())


def is_stop(req):
    cmd = req.get("cmd") if req["op"] == "set" else None
    if not isinstance(cmd, dict):
        return False
    if cmd.get("mode") in ("monitor", "off"):
        return True
    return req.get("stop") is True and cmd.get("mode") == "walk" and not any(cmd.get(k) for k in ("vx", "vy", "vtheta"))


def lease_refusal(req):
    """None after taking or renewing the lease for this request; else the answer that refuses it."""
    client, stop = req.get("client") or {}, is_stop(req)
    with lease_lock():
        d = holder()
        if d and d["id"] != client.get("id") and not stop and req["op"] != "take":
            return {"busy": True, "driver": view(d),
                    "error": f"{d['name']} is driving (last command {round(time.monotonic() - d['last'])} s ago). "
                             "Stop and Torque off always work; to drive, press \"Take over\" first"}
        if not client.get("id") and not stop:
            return {"driver": view(d), "error": "The page sent no driver id, reload the page and try again"}
        tmp = LEASE + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"id": client.get("id") or "anonymous", "name": str(client.get("name") or "unnamed")[:40],
                       "last": time.monotonic()}, f)
        os.replace(tmp, LEASE)
    return None


def lease_release(client_id):
    with lease_lock():
        d = holder()
        if d and d["id"] == client_id:
            os.remove(LEASE)


def brain_running():
    return subprocess.run(["pgrep", "-f", "python walk_wired.py"], stdout=subprocess.DEVNULL).returncode == 0


def tail(path, n=3):
    try:
        with open(path, errors="replace") as f:
            return [ln.strip() for ln in f.readlines()[-200:] if ln.strip()][-n:]
    except OSError:
        return []


def supply():
    try:
        with open(SUPPLY) as f:
            value = f.read().strip()
    except OSError:
        return "auto"
    return value if value in SUPPLIES else "auto"


def set_supply(value):
    if value not in SUPPLIES:
        raise ValueError(f"supply must be one of {SUPPLIES}, not {value!r}")
    try:
        with open(RUN) as f:
            if "duck-supply" not in f.read():
                raise RuntimeError("~/duck-run.sh on the A7Z predates the backpack switch and would ignore it: "
                                   "rerun guide/firmware/a7z/install_teleop.sh from the MacBook")
    except OSError:
        raise RuntimeError("~/duck-run.sh is missing on the A7Z: the brain cannot be started")
    tmp = SUPPLY + ".tmp"
    with open(tmp, "w") as f:
        f.write(value + "\n")
    os.replace(tmp, SUPPLY)
    if not brain_running():
        return False
    mode = (read() or {}).get("mode")
    if mode not in ("monitor", "off"):
        return False  # someone is driving: the brain is not pulled from under them
    return run_brain()


POLICY_ROOT = os.path.expanduser("~/policies")
POLICY_POINTER = os.path.expanduser("~/duck-policy")
PURE_S3 = "bw-s3-wh2-skills"
MIXED = "bw-tb2a1-s3fwd"
PURE_TB2 = "bw-tb2-a1-7499"
S3_HASH = "fae3bfae017a852f052b238ca8a637028f45a3df9c6dddaebb1f0537218e42ed"
TB2_HASH = "6a4f582d2bd9964c0c0f58e529732d67b1392f45422fa052a47e25fdab28e389"
ORIGINAL_PICK = "26a16fcffdbcdc20812a0b03773e4dcbdcafde77b8f73acfdcf6d8f98837b50b"
LEAN_PICK = "3eb59064d044d5faad14051f04e7002dd1ae6e9d7cb4abe3875b42c04dff9346"


MICHAEL = "step-s3-rj-s4-4496"
MICHAEL_DIR = os.path.expanduser("~/dock-stage/" + MICHAEL)
MICHAEL_FILES = {
    "dock_commander.onnx": "880a6b4ffd6d8154bcc828cb856cb392080627de5b7b7a060f16bc391162d297",
    "groundpick61.onnx": "ffbf5109982ff999b0ba53afe86b9ae731bbec679d67fb7f8ab4c52152c88872",
    "kick_left61.onnx": "d6928284dccd3dd61e08bf2f760effa74309fbefd97b2b31afb2a60f526d196a",
    "kick_right61.onnx": "147a32c388c6b19111b3ac3b550a9a6dc8b8bf267118af4d8c3712522eedb5af",
    "learned_target.onnx": "a4777268e421806d7c02077fe41a6fe1379217aeb0905d889de2e34c2bf05543",
    "nudge61.onnx": "c0e398bb1bca836f52fc9a6d3542d421441025786f31114ad82fb5da4bcf377e",
    "seepick61.onnx": "26a16fcffdbcdc20812a0b03773e4dcbdcafde77b8f73acfdcf6d8f98837b50b",
    "seepickpix61.onnx": "288557915925318eaa6458809f26549b96652c21ed35f3c2c8ee6c22beb7bad1",
    "seepickpix_dk61.onnx": "f2e9425677f06cdf04482e9d345a3a7b38cd55dcb4f680497aa4f3c655357576",
    "seepickpix_r161.onnx": "3602f9353480f6498d828108159b2641a9faaf1872be44045ab0a7831d733ca4",
    "sitstand61.onnx": "c6c40e35e726eabd803d633e090d112994f469921152448367953fbaf9799bc8",
    "stand61.onnx": "fae3bfae017a852f052b238ca8a637028f45a3df9c6dddaebb1f0537218e42ed",
    "walk61.onnx": "fae3bfae017a852f052b238ca8a637028f45a3df9c6dddaebb1f0537218e42ed"
}


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def policy_catalog():
    """Group complete bundles on this body. Keep distinct skill files and launcher arguments selectable."""
    try:
        with open(os.path.join(POLICY_ROOT, PURE_S3, "MANIFEST.json")) as f:
            body = json.load(f)["gate_model"]["variant"]
        names = sorted(os.listdir(POLICY_ROOT), key=lambda n: (n != PURE_S3, n != PURE_TB2, n != MIXED, n))
    except (OSError, ValueError, KeyError):
        return []
    groups = {}
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            continue
        try:
            with open(os.path.join(POLICY_ROOT, name, "MANIFEST.json")) as f:
                m = json.load(f)
            if (m.get("gate_model") or {}).get("variant") != body or (m.get("gate_model") or {}).get("planned"):
                continue
            slots = {k: v for k, v in m["files"].items() if k.endswith(".onnx")}
            args = tuple(m.get("brain_args") or [])
            gait, stand, pick = slots.get("walk61.onnx"), slots.get("stand61.onnx"), slots.get("seepick61.onnx")
            if not gait or not stand or any(os.path.basename(k) != k or not re.fullmatch("[0-9a-f]{64}", v)
                                            for k, v in slots.items()):
                continue
            if name == PURE_S3 and (gait != S3_HASH or stand != S3_HASH or pick != ORIGINAL_PICK or "walkfwd61.onnx" in slots):
                continue
            if name in (PURE_TB2, MIXED) and (m.get("robot_exam") or {}).get("stage") == "TB2":
                if (gait, stand, slots.get("walkfwd61.onnx"), pick) != (TB2_HASH, TB2_HASH, S3_HASH if name == MIXED else None, LEAN_PICK):
                    continue
            elif not (m.get("gate_passed") is True or m.get("forced")):
                continue
            key = (tuple(sorted(slots.items())), args)
            if key in groups:
                groups[key]["aliases"].append(name)
                continue
            label = {PURE_S3: "Original S3", PURE_TB2: "TB2", MIXED: "Mixed · S3 forward / TB2 reverse and turn"}.get(name, name)
            if name not in (MIXED, PURE_S3) and gait == S3_HASH:
                label += " · S3 gait"
            groups[key] = {"name": name, "label": label, "pick": (pick or "")[:8], "aliases": []}
        except (OSError, KeyError, TypeError, ValueError):
            continue
    choices = list(groups.values())
    if os.path.isfile(os.path.join(MICHAEL_DIR, "seepickpix_dk61.onnx")):
        choices.insert(3, {"name": MICHAEL, "label": "Michael · S3 gait / DK pickup", "pick": MICHAEL_FILES["seepickpix_dk61.onnx"][:8], "aliases": []})
    return choices


def running_policy():
    p = subprocess.run(["pgrep", "-f", r"^\S*python\S* walk_wired\.py( |$)"], capture_output=True, text=True)
    for pid in p.stdout.split():
        try:
            with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
                args = os.fsdecode(f.read()).split("\0")
            path = args[args.index("--models") + 1] if "--models" in args else ""
            hashes = {}
            if "--log" in args:
                meta = os.path.splitext(args[args.index("--log") + 1])[0] + ".meta.jsonl"
                try:
                    with open(meta) as f:
                        hashes = json.loads(f.readline(65536)).get("model_sha") or {}
                except (ValueError, OSError):
                    pass
            return path, hashes
        except (OSError, ValueError, IndexError):
            continue
    return None, {}


@contextlib.contextmanager
def policy_switch_lock(shared=False):
    with open(POLICY_POINTER + ".switch.lock", "a") as f:
        try:
            fcntl.flock(f, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A model switch is already running")
        yield


def select_policy(name):
    with policy_switch_lock():
        return switch_verified_policy(name)


def switch_verified_policy(name):
    if name not in {p["name"] for p in policy_catalog()}:
        raise ValueError("Unknown or unavailable policy bundle")
    if name == MICHAEL:
        dest = MICHAEL_DIR
        manifest = {"files": MICHAEL_FILES, "brain_args": []}
        with open(RUN) as f:
            if "dock-stage/run-s3-rj-s4-4496.sh" not in f.read():
                raise ValueError("The installed launcher does not yet route the Michael bundle")
        if not os.access(os.path.join(os.path.dirname(dest), "run-s3-rj-s4-4496.sh"), os.X_OK):
            raise ValueError("The Michael launcher is missing")
    else:
        dest = os.path.join(POLICY_ROOT, name)
        with open(os.path.join(dest, "MANIFEST.json")) as f:
            manifest = json.load(f)
    files = manifest["files"]
    if {k for k in files if k.endswith(".onnx")} != {os.path.basename(k) for k in glob.glob(dest + "/*.onnx")}:
        raise ValueError("Installed policies differ from the manifest")
    for path, expected in files.items():
        if os.path.basename(path) != path:
            raise ValueError("Invalid manifest filename")
        if file_sha(os.path.join(dest, path)) != expected:
            raise ValueError(f"{name}/{path} differs from its manifest")
    flags = os.path.join(dest, "brain-args")
    actual_args = []
    if os.path.isfile(flags):
        with open(flags) as f:
            actual_args = f.read().split()
    if actual_args != list(manifest.get("brain_args") or []):
        raise ValueError("Launcher arguments differ from the manifest")
    verified = {k: v for k, v in files.items() if k.endswith(".onnx")}
    current, hashes = running_policy()
    loaded = current == dest and all(hashes.get(k) in (v, v[:16]) for k, v in verified.items())
    if not loaded and current is not None:
        cmd = read() or {}
        mode = cmd.get("mode")
        if mode == "walk":
            if any(cmd.get(k) for k in ("vx", "vy", "vtheta")) or time.time() - os.stat(PATH).st_mtime < 2:
                raise ValueError("Release the walking controls for two seconds before switching")
        elif mode not in ("off", "stand", "monitor"):
            raise ValueError("The robot is busy; switch after the current action ends")
        if subprocess.run(["pgrep", "-f", r"^\S*python\S* (\S*/)?(pick_map|seepick|approach)\.py( |$)"],
                          stdout=subprocess.DEVNULL).returncode == 0:
            raise ValueError("The robot is finding or picking a ball")
    with tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(POLICY_POINTER), delete=False) as tmp:
        tmp.write(dest + "\n")
    os.replace(tmp.name, POLICY_POINTER)
    if current is None or loaded:
        return {"selected": name, "loaded": name if current else None, "verified": verified}
    run_brain()
    actual, hashes = running_policy()
    if actual != dest or not all(hashes.get(k) in (v, v[:16]) for k, v in verified.items()):
        raise RuntimeError(f"Selected {name}; running brain reports {actual or 'no model'}")
    return {"selected": name, "loaded": name, "verified": verified}


def start_brain():
    """Start walk_wired.py through ~/duck-run.sh and wait for its first fresh tick; False if one already runs."""
    if brain_running():
        return False
    return run_brain()


def run_brain():
    """~/duck-run.sh (which stops a running brain first) and wait for the new brain's first fresh tick."""
    if not os.access(RUN, os.X_OK):
        raise RuntimeError("~/duck-run.sh is missing on the A7Z: the brain cannot be started")
    suf = time.strftime("app%m%d-%H%M%S")
    log, out = os.path.join(LOGS, f"duck_wired_log_{suf}.jsonl"), os.path.join(LOGS, f"duck_wired_{suf}.out")
    subprocess.run([RUN, suf], check=True, timeout=15, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < START_S:
        time.sleep(0.2)
        try:
            if os.path.getsize(log) and time.time() - os.path.getmtime(log) < 1.0:
                return suf
        except OSError:
            pass
        if time.time() - t0 > 3.0 and not brain_running():
            raise RuntimeError("walk_wired.py quit at start: " + " | ".join(tail(out)))
    raise RuntimeError(f"walk_wired.py wrote no tick in {START_S:.0f} s: " + " | ".join(tail(out)))


def brain_notes():
    """The brain's last lines about torque, hardware errors and the IMU, from the newest stdout in ~/duck-logs."""
    outs = sorted(glob.glob(os.path.join(LOGS, "duck_wired_*.out")), key=os.path.getmtime)
    if not outs:
        return []
    try:
        with open(outs[-1], errors="replace") as f:
            lines = f.readlines()[-400:]
    except OSError:
        return []
    return [ln.strip() for ln in lines if NOTE.search(ln)][-3:]


def fresh(cmd):
    """Turn "new" values into unique ones: walk_wired acts on a quack counter or kick id only when it changes."""
    return {k: (int(time.time() * 1000) if v == "new" else v) for k, v in cmd.items()}


def main():
    print(json.dumps({"ready": True, "path": PATH, "current": read(), "supply": supply(), "driver": driver()}),
          flush=True)
    for line in sys.stdin:
        n = None
        active = contextlib.ExitStack()
        try:
            req = json.loads(line)
            n = req.get("n")
            if req["op"] == "policy-list":
                print(json.dumps({"n": n, "ok": True, "choices": policy_catalog()}), flush=True)
                continue
            if req["op"] == "read":
                print(json.dumps({"n": n, "ok": True, "current": read(), "notes": brain_notes(), "supply": supply(),
                                  "driver": driver()}), flush=True)
                continue
            if req["op"] == "driver":
                print(json.dumps({"n": n, "ok": True, "driver": driver(), "supply": supply()}), flush=True)
                continue
            if req["op"] == "release":
                lease_release(req.get("id"))
                print(json.dumps({"n": n, "ok": True, "driver": driver()}), flush=True)
                continue
            if req["op"] not in ("set", "merge", "supply", "take", "claim", "policy"):
                raise ValueError(f"unknown op {req['op']!r}")
            if req["op"] != "policy" and not is_stop(req):
                active.enter_context(policy_switch_lock(shared=True))
            refusal = lease_refusal(req)
            if refusal:
                print(json.dumps({"n": n, "ok": False, **refusal}), flush=True)
                continue
            if req["op"] in ("take", "claim"):
                print(json.dumps({"n": n, "ok": True, "driver": driver()}), flush=True)
                continue
            if req["op"] == "policy":
                result = select_policy(req.get("name"))
                print(json.dumps({"n": n, "ok": True, **result, "driver": driver()}), flush=True)
                continue
            if req["op"] == "supply":
                restarted = set_supply(req.get("supply"))
                print(json.dumps({"n": n, "ok": True, "supply": supply(), "restarted": restarted, "driver": driver()}),
                      flush=True)
                continue
            started = start_brain() if req.get("start") else False
            if req["op"] == "set":
                cmd = fresh(req["cmd"])
            else:
                cmd = {k: v for k, v in (read() or {"mode": "monitor"}).items() if k not in ONE_SHOT}
                cmd.update(fresh(req["patch"]))
            write(cmd)
            print(json.dumps({"n": n, "ok": True, "wrote": cmd, "started": started, "driver": driver()}), flush=True)
        except Exception as e:  # one bad request never ends the session
            print(json.dumps({"n": n, "ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)
        finally:
            active.close()


if __name__ == "__main__":
    main()
