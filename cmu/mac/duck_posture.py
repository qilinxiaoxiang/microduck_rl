#!/usr/bin/env python3
"""Read the MicroDuck's posture (standing, sitting, lying on back / front / left side / right side) from walk_wired logs.

Read-only. Use it instead of reading numbers by eye:
  python3 duck_posture.py LOG.jsonl              # last row of a log slice copied off the A7Z
  python3 duck_posture.py LOG.jsonl --segments   # posture changes over the whole slice (Mac only, never on the A7Z)
  python3 duck_posture.py --live                 # tails the newest brain log on the A7Z (40 rows) over ssh
  python3 duck_posture.py --gb 0.96 -0.04 -0.28  # classify a body-gravity reading quoted in a chat or a log line

Which numbers to read, and which not:
- `gb` in each log row is gravity in the BODY frame, as the policy sees it: x forward (nose), y left, z up, so
  upright reads [0, 0, -1]. This is the only IMU field that says how the trunk lies.
- `quat` and `acc` are the RAW BNO085 sensor frame. The sensor sits turned 90 deg about y (IMU_MOUNT_QUAT) and 90 deg
  about x (MOUNT_FIX) from the body, so sitting or standing upright, raw gravity lies along the sensor's x and its z
  reads about 0: read by eye, every raw quaternion convention says "lying". walk_brain.body_gravity() converts raw to
  body; this script repeats that conversion only to check a row whose gb is missing.
- `q` holds joint angles in the policy frame, in ID order 1..14 (walk_brain NAMES). Knee fold = (left_knee -
  right_knee) / 2: about 0 standing (HOME 0.005), 1.35 in the SIT keyframe.

Classes and thresholds (sources):
- trunk upright when tilt < 40 deg (gb z < -0.766). Sitting on the robot reads 4 to 25 deg (pitch -14 deg slumped
  back with torque off, 2026-11-24 13:16), so 40 deg leaves margin; tilt 40 to 60 deg is "tipped" (falling, or
  propped against something). 60 deg (gb z -0.5) is walk_brain FALLEN_Z (robotd fall_gravity_z), the lying line.
  - knees folded when knee fold >= 1.0 rad (team repo skill_reads.py seated criterion "knee >= 1.0 rad"; SIT
    keyframe 1.35, microduck_sitstand_env_cfg.py SITTING_TARGET_OVERRIDES). Then the ankle splits sit from bend:
    ankle = (left_ankle - right_ankle) / 2 under 0.7 rad is sitting (robot sit windows 0.17, SIT keyframe 0.0),
    0.7 or more is bending / squatting on the feet (groundpick bend windows 1.17 to 1.18). Source: brain log
    deploy1124-130450 (2026-11-24): sit 145-157 s and 292-301 s, bend 227-229 s, 263-265 s, 271-273 s.
  - standing: knee fold < 0.6 rad (walking 30-100 s median -0.05, stand 0.05 in the same log).
  - between: crouching (sitting down or rising).
- lying (tilt >= 60 deg): the largest of |gb x|, |gb y|, gb z names the side facing the floor:
  gb x < 0 on its back, gb x > 0 face down, gb y > 0 left side down, gb y < 0 right side down (2026-10-20 right side
  read y -0.9), gb z > 0 upside down.
What this cannot tell: held in the air versus on the floor with the same pose (ask Shawn, or read leg current with
torque on); which part of the body touches the floor while sitting.
"""
import argparse
import json
import math
import subprocess
import sys

# walk_brain.py NAMES: ID_TO_NAME for IDS 1..14 (guide/firmware/pi/microduck_rt/constants.py MOTOR_TO_ID)
NAMES = ["right_ankle", "right_knee", "right_hip_pitch", "right_hip_roll", "right_hip_yaw",
         "left_ankle", "left_knee", "left_hip_pitch", "left_hip_roll", "left_hip_yaw",
         "head_pitch", "neck_pitch", "head_yaw", "head_roll"]
UPRIGHT_GZ = -math.cos(math.radians(40))
LYING_GZ = -0.5
BEND_ANKLE = 0.7
SIT_KNEE = 1.0
STAND_KNEE = 0.6
# walk_brain.py MOUNT_FIX, constants.py IMU_MOUNT_QUAT, walk_brain IMU_PITCH_TRIM_DEG default (roll trim 0)
MOUNT_FIX = (0.7071068, 0.7071068, 0.0, 0.0)
IMU_MOUNT_QUAT = (0.7071068, 0.0, 0.7071068, 0.0)
PITCH_TRIM_DEG = 4.0


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def gb_from_quat(quat, pitch_trim_deg=PITCH_TRIM_DEG):
    """walk_brain.body_gravity for a raw (w, x, y, z) BNO085 quaternion."""
    h = math.radians(pitch_trim_deg) / 2
    trim_inv = (math.cos(h), 0.0, -math.sin(h), 0.0)
    q = qmul(qmul(qmul(quat, MOUNT_FIX), IMU_MOUNT_QUAT), trim_inv)
    w, xyz, v = q[0], q[1:], [0.0, 0.0, -1.0]
    t = [2 * c for c in _cross(xyz, v)]
    c2 = _cross(xyz, t)
    return [v[i] - w * t[i] + c2[i] for i in range(3)]


def classify(gb, q=None):
    gx, gy, gz = gb
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -gz))))
    nums = {"gb": [round(x, 3) for x in gb], "tilt_deg": round(tilt, 1),
            "pitch_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, gx)))), 1),  # + nose down
            "roll_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, gy)))), 1)}   # + left side down
    knee = None
    if q is not None and len(q) >= 10:
        j = dict(zip(NAMES, q))
        knee = (j["left_knee"] - j["right_knee"]) / 2
        nums.update(knee_fold=round(knee, 3), hip_pitch_fold=round((j["right_hip_pitch"] - j["left_hip_pitch"]) / 2, 3),
                    ankle=round((j["left_ankle"] - j["right_ankle"]) / 2, 3))
    if gz < UPRIGHT_GZ:
        if knee is None:
            return "trunk upright (standing or sitting: no joint angles to tell)", nums
        if knee >= SIT_KNEE:
            return ("sitting" if nums["ankle"] < BEND_ANKLE else "bending (squat on its feet)"), nums
        if knee < STAND_KNEE:
            return "standing", nums
        return "crouching (sitting down or rising)", nums
    side = max((abs(gx), "x"), (abs(gy), "y"), (gz, "z"))[1]
    if gz < LYING_GZ:
        way = {"x": "back" if gx < 0 else "forward", "y": "to its left" if gy > 0 else "to its right", "z": "?"}[side]
        return f"tipped {tilt:.0f} deg {way} (falling or propped)", nums
    if side == "x":
        return ("lying on its back" if gx < 0 else "lying face down"), nums
    if side == "y":
        return ("lying on its left side" if gy > 0 else "lying on its right side"), nums
    return "upside down", nums


def row_posture(row):
    gb = row.get("gb")
    src = "gb"
    if row.get("imu_valid") is False:
        return None, {"why": "imu_valid false in this row (no IMU sample yet)"}
    if not gb or not any(gb):
        if not row.get("quat"):
            return None, {"why": "no IMU sample in this row"}
        gb, src = gb_from_quat(row["quat"]), "quat->gb"
    label, nums = classify(gb, row.get("q"))
    nums["gravity_from"] = src
    nums["torque"] = row.get("torque")
    nums["mode"] = row.get("mode")
    return label, nums


def read_rows(lines):
    for ln in lines:
        try:
            yield json.loads(ln)
        except ValueError:
            continue


def live_lines(n=40):
    cmd = "f=$(ls -t /home/radxa/duck-logs/duck_wired_log_*.jsonl | grep -v meta | head -1); echo \"#$f\"; tail -n %d \"$f\"" % n
    out = subprocess.run(["ssh", "-o", "ConnectTimeout=8", "a7z", cmd], capture_output=True, text=True, timeout=30)
    return out.stdout.splitlines()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", nargs="?")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--segments", action="store_true", help="print every posture change in the file")
    ap.add_argument("--gb", nargs=3, type=float)
    ap.add_argument("--knee", type=float, help="knee fold (rad) to go with --gb")
    a = ap.parse_args(argv)
    if a.gb:
        q = None
        if a.knee is not None:
            q = [0.0] * 14
            q[NAMES.index("left_knee")], q[NAMES.index("right_knee")] = a.knee, -a.knee
        label, nums = classify(a.gb, q)
        print(label, json.dumps(nums))
        return 0
    if a.live:
        lines = live_lines()
        if lines and lines[0].startswith("#"):
            print("log", lines[0][1:])
    elif a.log:
        lines = open(a.log)
    else:
        ap.error("give a log slice, --live or --gb")
    rows = [r for r in read_rows(lines) if isinstance(r, dict)]
    if not rows:
        print("no log rows")
        return 1
    if a.segments:
        # a posture is printed once it has held 0.25 s, so a boundary crossing does not flicker
        t0, last, cand = rows[0].get("t", 0.0), None, None
        for r in rows:
            label, nums = row_posture(r)
            if not label:
                continue
            if label.startswith("tipped"):  # one segment per direction, not per degree
                label = "tipped " + label.split(" deg ")[1].split(" (")[0]
            if label == last:
                cand = None
            elif cand is None or cand[0] != label:
                cand = (label, r.get("t", 0.0), nums)
            elif r.get("t", 0.0) - cand[1] >= 0.25:
                print(f"{cand[1] - t0:8.2f} s  {label:34s} {json.dumps(cand[2])}")
                last, cand = label, None
        return 0
    label, nums = row_posture(rows[-1])
    print(label or "unknown", json.dumps(nums))
    if rows[-1].get("quat") and rows[-1].get("gb"):
        chk = gb_from_quat(rows[-1]["quat"])
        if max(abs(x - y) for x, y in zip(chk, rows[-1]["gb"])) > 0.05:
            print("note: logged gb differs from the default-trim conversion by more than 0.05 (pack pitch trim in use?)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
