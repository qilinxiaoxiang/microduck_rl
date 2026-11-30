#!/usr/bin/env bash
# Straight bursts for an arm's burst table, measured by the servos (odom_report.py), no ball and no camera.
# Each burst is the command steplook.py sends: walk vx 0.25, vtheta VTH_STRAIGHT, for_s T (walk_wired ends it by
# itself). Before each one the body must be still; after it, SETTLE_S at zero for odom_report's settled distance.
# Run from the repo root, one block of BLOCK bursts per call (about 70 cm of floor):
#   cmu/step/burst_series.sh OUT.txt BLOCK_INDEX        # blocks 0..9 of SERIES; the times go to OUT.txt
# Then: python cmu/step/odom_report.py <the brain log> for the distances (the log name is printed).
# It stops at once, writing nothing more, if the brain leaves walk mode (a guard trip, or a page's Stop / Torque off).
set -uo pipefail
OUT=${1:?output path}; B=${2:?block index}
BLOCK=5
SERIES=(0.8 1.3 0.4 1.0 0.6  0.6 0.4 1.3 0.8 1.0  1.0 0.8 0.6 0.4 1.3  1.3 1.0 0.4 0.6 0.8  0.4 0.6 1.0 1.3 0.8
        0.8 0.4 0.6 1.0 1.3  1.0 1.3 0.8 0.6 0.4  0.6 1.0 1.3 0.8 0.4  1.3 0.8 1.0 0.4 0.6  0.4 1.3 0.6 0.8 1.0)
TS="${SERIES[*]:$((B * BLOCK)):$BLOCK}"
[ -n "$TS" ] || { echo "no block $B"; exit 2; }
ssh -o BatchMode=yes -o ConnectTimeout=8 a7z "~/.venvs/duck-policy/bin/python -u - $B $TS" <<'EOF' 2>&1 | grep -v "WARNING: connection\|store now\|may need to be upgraded" | tee -a "$OUT"
import glob, json, math, os, sys, time
B, TS = int(sys.argv[1]), [float(t) for t in sys.argv[2:]]
CMD, VX, VTH = "/tmp/duck_cmd.json", 0.25, 0.002          # steplook.VX, steplook.VTH_STRAIGHT
STILL_GYRO, STILL_S, STILL_WAIT_S, SETTLE_S = 0.25, 1.0, 10.0, 4.0
log = max(glob.glob(os.path.expanduser("~/duck-logs/duck_wired_log_*.jsonl")), key=os.path.getmtime)
f = open(log); f.seek(0, 2); last = {}
def row():
    global last
    for l in f:
        if l.startswith("{"):
            try:
                last = json.loads(l)
            except ValueError:
                pass
    return last
def write(c):
    tmp = CMD + ".burst.tmp"
    open(tmp, "w").write(json.dumps(c)); os.replace(tmp, CMD)
def stop(why):
    print(f"STOP block {B}: {why}", flush=True); sys.exit(3)
t_wait = time.time()
while not row():   # the first fresh row (the log is read from its end)
    if time.time() - t_wait > 3.0:
        stop("no fresh row in the brain log (is the brain running?)")
    time.sleep(0.02)
print(f"block {B}: bursts {TS}; brain log {os.path.basename(log)}", flush=True)
for k, T in enumerate(TS):
    t0, still_since = time.time(), None
    while True:
        r = row()
        if r.get("mode") != "walk":
            stop(f"the brain is in {r.get('mode')} mode (a guard trip or a page's command): nothing more is written")
        g = r.get("gyro") or [9, 9, 9]
        if math.hypot(*g) < STILL_GYRO:
            still_since = still_since or time.time()
            if time.time() - still_since >= STILL_S:
                break
        else:
            still_since = None
        if time.time() - t0 > STILL_WAIT_S:
            stop("the body did not come to rest")
        time.sleep(0.05)
    t_start = time.time()
    write({"mode": "walk", "vx": VX, "vy": 0.0, "vtheta": VTH, "for_s": T})   # once: walk_wired restarts for_s on a rewrite
    end = t_start + T + SETTLE_S
    while time.time() < end:
        r = row()
        if r.get("mode") != "walk":
            stop(f"the brain left walk mode during burst {B * 5 + k} ({r.get('mode')})")
        time.sleep(0.05)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -(r.get("gb") or [0, 0, -1])[2]))))
    print(f"BURST n {B * 5 + k} T {T} start {t_start:.2f} first_of_block {int(k == 0)} tilt_after {tilt:.1f}", flush=True)
write({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0})
print(f"BLOCK {B} DONE", flush=True)
EOF
