#!/usr/bin/env python3
"""One name-call look for Voice Mochi (R18): when voice_actor.py has heard "Mochi" and quacked, this runs namecall.py's
own look once (head up toward the caller, face finder, attention, drift home) if the duck stands idle, and does
nothing if it is busy. The quack stays voice_actor's; this program never plays one.

  python3 namecall_look.py [--lag SAMPLES --peak P]      # A7Z, started by voice_actor.py on an "ack"

Idle and busy are namecall.BrainGate.idle_why_not (the --follow-brain rule): idle is the walking policy at zero command,
no timed burst, no head pose another program wrote, no approach.py / seepick.py / pick_loop.py / ... running, nobody
else holding the phone app's driver lease, and no speed in the brain's rows of the last 3 s. Anything else, or anything
unreadable, is busy. While the look runs the same checks repeat every tick (the process list every 0.5 s); a task that
starts takes the head back at once and this program exits without writing again. SIGTERM (voice_actor before a fetch or
a stop) ends the look and leaves the plain zero-command walk, so the policy's own head pose returns.

Direction: Voice Mochi hears the call on the two ears only (ch0 left, ch1 right). ear_pair_lag() turns the wake's
stereo audio into the left-right GCC-PHAT lag that namecall.respond already reads as the side (12 of 12 sides on
camera-confirmed calls): with a clear lag the first look goes to bearing_prior.json's look angle on that side, without
one it goes straight ahead and up, and the face finder centres the caller either way. There is no front/back from two
ears; a caller behind is looked for in front first, as namecall does.

Head yaw is capped at --yaw-cap (default 0.6 rad): the S3 walking set has no robot record of head commands (2026-11-27
note: S3 trained with head yaw to about +-0.6 rad), against namecall's 1.40 on walk61.

Caller memory (R19): at the look's first face lock this program writes CALLER_FILE (/tmp/duck_caller.json, tmp file +
rename) with where the caller stood: the world bearing (IMU yaw from the brain's newest tick + the head yaw that
centres the face), the head pitch, a range from the face size, the side cue and, when the face finder could embed the
face, its 512-d ArcFace embedding. A look without a face lock leaves only its round record (R21, below).
read_caller(max_age_s, round_id=None) is the reader for the return leg (R20).

Rounds (R21): a round is one look (a "Mochi" that finds the duck idle). The look writes CALLER_FILE at its start with
a fresh round id and caller false, so a round without a face lock has no caller and never the previous round's;
read_caller() returns None for such a record and, given round_id, for any other round; read_round() gives the current
round whatever it holds. With several faces in the frame of the lock the caller is the one face on the ears' side
(side_lag), not the largest; no side, or none or several on that side, records caller_unsure (the largest face's
place is kept, its face is matched but not added to the store). caller_faces.pick_round_caller() finds the round's
caller among the faces of a later frame (R20).

Who called (R19 b): when the record carries the embedding, caller_faces.CallerFaces (a SQLite store under the duck
user's home, --faces, default ~/duck-state/caller_faces.sqlite) compares it with every face kept from earlier calls
(cosine >= 0.40, pet/identity's face match value) and adds it: the record and the log get who = {person, match "same" |
"new", score, second, owner_candidate}. The first person the store ever keeps is the owner candidate. A store failure
leaves who = {error} and the rest of the record as before.

Prints one JSON line when it decides ({"look": true|false, "why": ...}) and one when it ends ({"end": ...}).
"""
import argparse
import json
import math
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LOOK_YAW_CAP = 0.6
LOOK_MAX_S = 25.0

CALLER_FILE = "/tmp/duck_caller.json"
# Range from face size (R19). Assumed adult sizes, not measured on Shawn: eye centre to eye centre 0.063 m (the IPD
# face-view-20261029 plans with) and the SCRFD box height 0.18 m (brow to chin, WIDER-style box). Each cue only shrinks
# when the face is foreshortened (the IPD when the head turns away, the box height when the duck looks up at a standing
# face from below), so the nearer of the two ranges is taken. Pixels: facefind turns px into angles with its datasheet
# F_PX (359.5); they are turned back to px and divided into the calibrated focal length of u20cam_intrinsics.json
# (fx 534.2 px, cam_calib 2026-10-30), with the pinhole small-angle form range = size_m * fx / size_px (good near
# the image centre, where the look holds the face).
FACE_IPD_M = 0.063
FACE_BOX_H_M = 0.18
INTRINSICS = os.path.join(HERE, "u20cam_intrinsics.json")


def focal_px(path=INTRINSICS):
    """The calibrated horizontal focal length in px of the 640 x 360 frame, else facefind's datasheet F_PX."""
    try:
        with open(path) as f:
            d = json.load(f)
        if d.get("width") == 640 and float(d["fx"]) > 0:
            return float(d["fx"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    from facefind import F_PX
    return F_PX


def face_range_m(face, fx=None):
    """(range m, cue) of a facefind sighting from its eye distance ("ipd") and box height ("size"), both angles in
    facefind's F_PX units; the nearer estimate wins (see FACE_IPD_M). (None, None) without a usable size."""
    from facefind import F_PX
    fx = focal_px() if fx is None else float(fx)
    est = []
    if face.get("ipd"):
        est.append((FACE_IPD_M * fx / (float(face["ipd"]) * F_PX), "ipd"))
    if face.get("size"):
        est.append((FACE_BOX_H_M * fx / (float(face["size"]) * F_PX), "box_h"))
    if not est:
        return None, None
    r, cue = min(est)
    return round(r, 3), cue


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def imu_yaw_of_row(row):
    """IMU heading (rad, + left) of a brain tick row, the way approach.parse_state reads it; None without a quat."""
    if not row or not row.get("quat"):
        return None
    try:
        from walk_brain import body_quat, yaw_of
        return float(yaw_of(body_quat(row["quat"])))
    except Exception:          # noqa: BLE001 - no walk_brain or a bad row: no world heading
        return None


def write_json_atomic(path, rec):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(rec, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def caller_record(t, face, gaze_yaw, gaze_pitch, imu_yaw, side=None, side_lag=None, lag=None, peak=None, fx=None):
    """The R19 record. head_yaw is the yaw that centres the face (gaze at the frame minus the face's offset; + left),
    bearing = wrap(imu_yaw + head_yaw) in the IMU heading frame (None without an IMU yaw), bearing_body = head_yaw."""
    head_yaw = wrap(float(gaze_yaw) - float(face.get("yaw_err", 0.0)))
    head_pitch = float(gaze_pitch) + float(face.get("pitch_err", 0.0))
    rng, cue = face_range_m(face, fx)
    rec = dict(t=round(float(t), 3), bearing=None if imu_yaw is None else round(wrap(imu_yaw + head_yaw), 4),
               imu_yaw=None if imu_yaw is None else round(float(imu_yaw), 4), head_yaw=round(head_yaw, 4),
               bearing_body=round(head_yaw, 4), head_pitch=round(head_pitch, 4),
               gaze_yaw=round(float(gaze_yaw), 4), gaze_pitch=round(float(gaze_pitch), 4),
               range_m=rng, range_cue=cue, face_size=face.get("size"), face_ipd=face.get("ipd"), score=face.get("score"),
               side=side, side_lag=side_lag, lag=lag, peak=peak,
               units="rad; yaw + left; head_pitch is namecall's gaze pitch up (express rad) plus the face offset")
    if face.get("embedding") is not None:
        rec["embedding"] = list(face["embedding"])
    return rec


def read_caller(max_age_s=None, path=CALLER_FILE, now=time.time, round_id=None):
    """The newest caller record (dict, with age_s added), or None when there is none, it is unreadable, it is older
    than max_age_s (None = any age), its round had no face lock (caller false, R21), or round_id is given and the
    record belongs to another round. Records written before rounds existed (no round, no caller key) still read."""
    try:
        with open(path) as f:
            rec = json.load(f)
        age = now() - float(rec["t"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if rec.get("caller") is False or (round_id is not None and rec.get("round") != round_id):
        return None
    if max_age_s is not None and age > max_age_s:
        return None
    rec["age_s"] = round(age, 2)
    return rec


def ear_pair_lag(stereo, noise_share=0.3, snr_db=3.0):
    """(lag, peak) of the left ear against the right over the last seconds of stereo audio around the wake (n x 2 at
    48 kHz, ch0 left, ch1 right), on namecall.CallLocaliser's own STFT, band and lag grid, so lag and peak read like the
    live "left-right" pair namecall.respond takes the side from (positive lag = the left ear later = the caller on the
    right; SIDE_LAG_MIN, SIDE_LAG_MIN_PEAK). Without namecall's onset the noise is the quietest noise_share of the
    frames, and the bins weigh by their SNR over it (the localiser's "soft" weight)."""
    import numpy as np
    import namecall as nc
    loc = nc.CallLocaliser(channels={"left": 0, "right": 1, "back": 0})
    x = np.asarray(stereo, np.float32)
    x = x - x.mean(axis=0)
    F = loc.stft(x)                                                     # (frames, 2, bins)
    if len(F) < 8:
        return None, 0.0
    power = (np.abs(F) ** 2).min(axis=1)                                 # both ears
    level = power.sum(axis=1)
    quiet = level <= np.quantile(level, noise_share)
    npsd = power[quiet].mean(axis=0) + 1e-14
    w = np.clip(10 * np.log10(power / npsd[None] + 1e-12) - snr_db, 0.0, 15.0) / 15.0
    total = float(w.sum())
    if total <= 0:
        return None, 0.0
    g = F[:, 0] * np.conj(F[:, 1])
    g = g / (np.abs(g) + 1e-30)
    acc = (g * w).sum(axis=0).astype(np.complex64) / total
    r = (loc.lag_mat @ acc).real
    k = int(np.argmax(r))
    return round(float(loc.lags[k]), 2), round(float(r[k]), 3)


def emit(**rec):
    rec["t"] = round(time.time(), 3)
    print(json.dumps(rec), flush=True)


class Stop(Exception):
    pass


def new_round_id(t):
    return f"r{int(round(float(t) * 1000))}-{os.getpid()}"


def read_round(path=CALLER_FILE):
    """The current round's record (R21), caller or not, or None (no file, unreadable)."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def start_round(caller_path, round_id, t, side=None, side_lag=None, lag=None, peak=None):
    """R21: the round's first record, before any face: caller false. A face lock later in the round replaces it."""
    rec = dict(round=round_id, round_t=round(float(t), 3), t=round(float(t), 3), caller=False, side=side,
               side_lag=side_lag, lag=lag, peak=peak)
    write_json_atomic(caller_path, rec)
    return rec


def choose_caller_face(sight, gaze_yaw, side_cue):
    """R21: the face of the round's caller among the faces of one sight. Returns (face, choice, unsure).
    One face: that face ('only'). Several: the one face whose body yaw (gaze yaw - yaw_err, + left) is on the ears'
    side (side_cue +1 left, -1 right) ('side'); no side cue, or zero or several faces on that side: the largest,
    unsure ('unsure: ...')."""
    faces = [f for f in (sight.get("faces") or []) if "yaw_err" in f] or [sight]
    if len(faces) == 1:
        f = faces[0]
        if f is not sight and f.get("embedding") is None and sight.get("embedding") is not None:
            f = dict(f, embedding=sight["embedding"])
        return f, "only", False
    largest = max(faces, key=lambda f: f.get("size") or 0.0)
    if side_cue not in (1, -1):
        return largest, f"unsure: {len(faces)} faces and no side from the ears", True
    on = [f for f in faces if side_cue * (float(gaze_yaw) - float(f.get("yaw_err", 0.0))) > 0]
    if len(on) == 1:
        return on[0], "side", False
    return largest, f"unsure: {len(on)} of {len(faces)} faces on the ears' side", True


SIGHT_KEYS = ("yaw_err", "pitch_err", "size", "score", "width", "ipd", "embedding")


class CallerFollow:
    """R21: the face finder as namecall's attention sees it, with latest() reporting the round's caller face instead
    of the largest one, so the head turns to and follows the face the ears chose.

    At the first frame with several faces the caller is choose_caller_face's pick (the one face on the ears' side; when
    unsure, the largest, as before). From then on each frame's face nearest the caller's body yaw (gaze yaw at the
    frame - yaw_err, + left) is the caller, so the head stays on that person as it turns. A frame with one face passes
    as it is. Everything else (wake, want_embedding, latest_person, stop, ...) is the wrapped finder's."""

    def __init__(self, finder, n, side_cue):
        self._f, self._n = finder, n
        self.side_cue = side_cue if side_cue in (1, -1) else None
        self.target_yaw = None
        self.choice = None

    def __getattr__(self, name):
        return getattr(self._f, name)

    def _gaze_yaw(self, t, now):
        gy, gp = self._n.head.gaze(now)
        return self._n._gaze_at(t, gy, gp)[0]

    def latest(self, now=None, *args, **kw):
        s = self._f.latest(now, *args, **kw)
        if s is None:
            return None
        faces = [f for f in (s.get("faces") or []) if "yaw_err" in f]
        if len(faces) < 2:
            return s
        now = time.time() if now is None else now
        fy = self._gaze_yaw(s["t"], now)
        if self.target_yaw is None:
            face, self.choice, _ = choose_caller_face(s, fy, self.side_cue)
        else:
            face = min(faces, key=lambda f: abs(wrap(fy - float(f["yaw_err"]) - self.target_yaw)))
        self.target_yaw = wrap(fy - float(face["yaw_err"]))
        out = {k: v for k, v in s.items() if k not in SIGHT_KEYS}
        out.update({k: face[k] for k in SIGHT_KEYS if k in face})
        out["caller_choice"] = self.choice
        return out


def who_called(rec, faces_path, log=None, store=True):
    """R19 b: rec's embedding against the remembered callers (caller_faces); sets rec["who"] and returns it.
    store=False (caller unsure, R21) matches without adding the face."""
    if rec.get("embedding") is None or faces_path is False:
        return None
    try:
        import caller_faces
        who = caller_faces.observe_once(rec["embedding"], t=rec["t"], path=faces_path,
                                        quality=float(rec.get("score") or 1.0), store=store)
    except Exception as e:           # noqa: BLE001 - a bad store never stops the look
        who = dict(error=repr(e))
        if log is not None:
            log.write("warn", why=f"caller face store: {e!r}")
    rec["who"] = who
    return who


def remember_caller(n, caller_path, lag=None, peak=None, side=None, side_lag=None, faces_path=None, round_id=None,
                    round_t=None):
    """Wrap n._bearing_seen so the first face lock of this look writes the R19 caller record (and rewrites it once
    when a later frame brings the embedding the first one lacked). Returns the state dict (record, writes)."""
    import namecall as nc
    mem = dict(record=None, writes=0)
    orig = n._bearing_seen

    def seen(now_, source, gaze_yaw, gaze_pitch, sight):
        orig(now_, source, gaze_yaw, gaze_pitch, sight)
        if source != "face":
            return
        has_emb = sight.get("embedding") is not None or any(
            f.get("embedding") is not None for f in sight.get("faces") or [])
        if mem["record"] is not None and ("embedding" in mem["record"] or not has_emb):
            return
        face, choice, unsure = choose_caller_face(sight, gaze_yaw, side_lag if side_lag in (1, -1) else None)
        row = nc.tail_json(n.gate.log) if n.gate is not None and n.gate.log else None
        rec = caller_record(sight.get("t", now_), face, gaze_yaw, gaze_pitch, imu_yaw_of_row(row), side=side,
                            side_lag=side_lag, lag=lag, peak=peak)
        rec.update(round=round_id, round_t=round_t, caller=True, caller_choice=choice, caller_unsure=unsure,
                   n_faces=len(sight.get("faces") or [sight]))
        who_called(rec, faces_path, n.log, store=not unsure)
        try:
            write_json_atomic(caller_path, rec)
        except OSError as e:
            n.log.write("warn", why=f"caller record not written: {e!r}")
            return
        mem["record"], mem["writes"] = rec, mem["writes"] + 1
        n.log.write("caller", **{k: v for k, v in rec.items() if k != "embedding"}, embedding=("embedding" in rec))

    n._bearing_seen = seen
    return mem


def run_look(lag=None, peak=None, cmd=None, brain_logs=None, yaw_cap=LOOK_YAW_CAP, max_s=LOOK_MAX_S, face=True,
             now=time.time, sleep=time.sleep, procs=None, log_path=None, tick_s=0.02, finder=None,
             caller_path=CALLER_FILE, faces_path=None, round_id=None):
    """The look, once. Returns the end record. faces_path: the R19 face store (None = caller_faces' default,
    False = none); round_id: this round's id (R21; None = a new one). procs: a callable for the task-process scan (tests); finder: a face
    finder object, or a callable taking the NameCall and returning one (tests), used instead of facefind's."""
    import namecall as nc
    argv = ["--follow-brain", "--no-sound", "--no-person", "--no-keepalive"]
    if cmd:
        argv += ["--cmd", cmd]
    if brain_logs:
        argv += ["--brain-logs", brain_logs]
    a = nc.parse_args(argv)
    log = nc.Log(log_path, echo=False)
    n = nc.NameCall(a, log, now=now)
    n.head.yaw_cap = min(float(yaw_cap), nc.YAW_CAP)
    scan = procs or (lambda: nc.procs_named(nc.TASK_SCRIPTS))
    running = scan()
    ok, st = n.gate_ok()
    why = None if ok else (st or {}).get("why") or "no brain"
    if ok and st and st.get("mode") == "stand":
        why = "brain in stand mode (open-loop stand carries no head move)"
    if why is None:
        why = n.gate.idle_why_not(st, own=None, procs=running)
    if why:
        emit(look=False, why=f"busy, quack only: {why}")
        return dict(end="busy", why=why)
    det = dict(t=now(), keyword="MOCHI", source="voice_actor", az_rad=0.0, az_deg=0.0)
    if lag is not None:
        det["pairs"] = {"left-right": dict(lag=float(lag), peak=float(1.0 if peak is None else peak))}
    if finder is not None:
        n.finder = finder(n) if callable(finder) else finder
    elif face and not getattr(a, "no_face", False):
        try:
            from facefind import FaceFinder
            n.finder = FaceFinder(person=False, on_demand=True).start()
        except Exception as e:       # no camera daemon or models: the look holds the heard direction
            n.finder = None
            log.write("warn", why=f"face finder not started: {e!r}")
    want = getattr(n.finder, "want_embedding", None)
    if want is not None:
        want(1)                      # R19: the caller's face, once per look
    rec = n.respond(det, now())
    if n.finder is not None:   # R21: the head follows the face the ears chose, not the largest face
        n.finder = CallerFollow(n.finder, n, rec.get("side_lag"))
    round_t = now()
    round_id = round_id or new_round_id(round_t)
    try:
        start_round(caller_path, round_id, round_t, side=rec.get("side"), side_lag=rec.get("side_lag"), lag=lag,
                    peak=peak)
    except OSError as e:
        log.write("warn", why=f"round record not written: {e!r}")
    log.write("round", round=round_id, round_t=round(round_t, 3))
    mem = remember_caller(n, caller_path, lag=lag, peak=peak, side=rec.get("side"), side_lag=rec.get("side_lag"),
                          faces_path=faces_path, round_id=round_id, round_t=round(round_t, 3))
    emit(look=True, side=rec.get("side"), side_lag=rec.get("side_lag"), target_yaw=rec.get("target_yaw"),
         yaw_cap=n.head.yaw_cap)
    t0 = now()
    next_scan = t0 + 0.5
    end, taken = "done", False
    try:
        while True:
            t = now()
            if t >= next_scan:
                running, next_scan = scan(), t + 0.5
                ok, st = n.gate_ok()
                if not ok:
                    end, taken = f"brain left rest: {st.get('why') if st else 'no brain'}", True
                    break
            busy = n.gate.busy_now(None, own=n._own_cmd(), procs=running)
            if busy:
                end, taken = f"busy: {busy}", True
                break
            if not n.motion_tick(t):
                end, taken = "control file taken by another program", True
                break
            if not n.head.active and n.attend_until is None and n.turn is None:
                break
            if t - t0 > max_s:
                end = "time cap"
                break
            sleep(tick_s)
    except Stop:
        end = "stopped (SIGTERM)"
    finally:
        if n.finder is not None:
            try:
                n.finder.stop()
            except Exception:
                pass
        if not taken and n.writer is not None:
            cur = nc.read_cmd_file(n.writer.path)
            if n.writer.mine is not None and nc.without_quack(cur) == nc.without_quack(n.writer.mine):
                n.writer.write(None)   # the plain zero-command walk: the policy's own head pose comes back
    out = dict(end=end, s=round(now() - t0, 2), writes=n.writer.writes if n.writer else 0,
               caller=mem["record"] is not None, caller_writes=mem["writes"],
               who=(mem["record"] or {}).get("who"), round=round_id,
               caller_unsure=(mem["record"] or {}).get("caller_unsure"))
    emit(**out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lag", type=float, default=None, help="left-right ear lag of the call, 48 kHz samples (ear_pair_lag)")
    ap.add_argument("--peak", type=float, default=None, help="its GCC-PHAT peak")
    ap.add_argument("--cmd", default=None)
    ap.add_argument("--brain-logs", default=None)
    ap.add_argument("--yaw-cap", type=float, default=LOOK_YAW_CAP)
    ap.add_argument("--max-s", type=float, default=LOOK_MAX_S)
    ap.add_argument("--no-face", action="store_true")
    ap.add_argument("--caller", default=CALLER_FILE, help="R19 caller record written at the first face lock")
    ap.add_argument("--faces", default=None, help="R19 face store (default $NAMECALL_FACES_DB or "
                    "~/duck-state/caller_faces.sqlite)")
    ap.add_argument("--round", default=None, help="R21 round id (default: a new one from the clock and pid)")
    ap.add_argument("--log", default=os.path.expanduser(time.strftime("~/duck-logs/namecall_look_%m%d-%H%M%S.jsonl")))
    a = ap.parse_args(argv)

    def term(*_):
        raise Stop()
    signal.signal(signal.SIGTERM, term)
    run_look(lag=a.lag, peak=a.peak, cmd=a.cmd, brain_logs=a.brain_logs, yaw_cap=a.yaw_cap, max_s=a.max_s,
             face=not a.no_face, log_path=a.log, caller_path=a.caller, faces_path=a.faces,
             round_id=a.round)


if __name__ == "__main__":
    main()
