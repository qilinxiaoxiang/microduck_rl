#!/usr/bin/env python3
"""R20 return leg of a fetch: walk back to the duck's start spot, or to this round's caller when the caller is in
view, and face the caller. Position from a filter (no single source alone): walk command x speed and IMU heading
predict, the camera measures.

  python3 fetch_home.py --mark-start            # A7Z, brain running: save the start pose when the round starts
  python3 fetch_home.py --track [--max-s 600]   # beside the fetch (background): start views + camera-fused pose
  python3 fetch_home.py --where                 # print the pose estimate since the mark (no motion)
  python3 fetch_home.py --go-home [--max-s 60]  # after the pick: to the caller or the start spot, face the caller

Start (--mark-start): the brain's newest row gives the IMU yaw; the start file (/tmp/duck_fetch_start.json) keeps it
with the walk_wired log path and its byte size at that moment. The start spot is the origin.

Pose (home_vision.HomeFusion): the start spot is tracked as a target in the foot frame by ball_fusion.BallFusion,
the approach's EKF. Predict, every brain row: the command in force (the row's "cmd", so approach.py's, seepick.py's
or the app's walking all count) through ball_fusion.speed_prior (speeds and their spread fitted on the robot's
2026-11-28 truth moves, move-scatter/moves_final.json: about 0.12 m/s at vx 0.25, sd 0.06; turning in place carries
the body about 0.025 m/s forward) with the IMU heading. Measure: floor visual odometry (home_vision.FloorOdometry:
consecutive head-camera frames warped onto the floor with the joints of their capture time, rigid-registered in metres)
as a speed reading, and start-view fixes (home_vision.StartViews: the floor top views stored at the start spot,
matched against the current view) as a position reading. Shawn 2026-11-28: command x speed alone is not usable for a
walking robot, the camera alone is not enough either; each source goes in with its measured noise.
--track (started right after --mark-start, in the background, it only reads) keeps up to six start views from the
frames seen before the first walk command (seepick's scan looks at the start spot) and runs the fusion with the
camera through the fetch; it writes /tmp/duck_fetch_track.json (filter state) and /tmp/duck_fetch_start_views.npz.
--go-home takes the tracker's state when it is fresh, else replays the rows since the mark with command and IMU only
(the camera fixes on the way back still apply; the result says which). The class Odometry below is the earlier
command-only integration, kept for fetch_home_sim.py and its tests; the robot path never uses it alone.

Return: caller first (R20 "look at them when they are in view"): turn to this round's caller bearing, look; when the
person finder sees that person (the face, when visible, must be this round's caller by caller_faces.pick_round_caller),
walk toward the person's foot point on the floor (range from the box bottom through DuckKin, tracked by its own
BallFusion), stop at CALLER_STOP_M and centre on the face (the face hold below). Else home: turn in place toward the
start (approach.py's in-place turn), walk bursts of at most BURST_M_MAX at VX steering on the IMU, stand after each
burst, try a start-view fix, re-close the heading when off by more than TURN_TOL. Within DONE_R of the start on the
estimate, the duck turns to the start heading (the direction the start views look, so the stored floor patch is in
view) and takes a fix: within DONE_R it is home, else it walks the rest (VERIFY_MAX times at most); no fix there is
reported (home on command, IMU and VO only).
Face: the caller from /tmp/duck_caller.json (R19, namecall_look.read_caller: t, bearing world rad = IMU yaw + head yaw, head_pitch rad up, range_m)
only when it is this round's (R21: each round may have a different caller): its round id equals the one --mark-start
saved from the caller file, or, when either has no round id, its t is at or after the mark and no older than
CALLER_MAX_AGE_S. --mark-start runs when the round starts (the call is heard), before the look writes the record. With
range_m the duck
faces the caller's spot from where it stopped, else the stored bearing. Without a fresh caller it faces the start
heading. Then the head looks up toward the stored pitch (namecall units: rad up from the policy default, so head_pitch
= DEFAULT - pitch, within namecall's FACE_PITCH cap), or namecall.LOOK_PITCH without a caller.
Face hold (R20 with R7, R21): when this round's caller record carries a face embedding, the face finder (facefind,
started at --go-home, on demand) looks for SEEK_S; caller_faces.pick_round_caller finds the face of this round's caller
among the faces in view; 'caller': the head centres on that face and holds the gaze 5-10 s (R7), then drifts home;
'unsure' or 'none': the duck keeps facing the bearing with the look-up head. --mark-start takes the round id from
namecall_look.read_round (the round record, caller false until the face lock), not read_caller.

It writes only walk commands at zero or VX with vtheta and a head pose (the jaw is never in a command, so a held ball
stays held: walk_wired keeps the jaw goal until a jaw key). It yields without writing again, as approach.py does, when
the brain is not in walk mode, torque is off, or the control file holds a command that is neither its own nor the
brain's for_s stop of it (the app's Stop or drive, another program); stale state while walking writes a stop.
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import approach as apc  # noqa: E402  (read only: constants, wrap, parse_state, send_file, find_log)

START_FILE = "/tmp/duck_fetch_start.json"
CALLER_FILE = "/tmp/duck_caller.json"
CMD_FILE = "/tmp/duck_cmd.json"

VX = apc.VX
VTH_SPIN = apc.VTH_SPIN
VTH_ARC = apc.VTH_ARC
K_TURN = apc.K_TURN
FACE_SPRING = apc.FACE_SPRING
CMD_PERIOD_S, CMD_FOR_S = apc.CMD_PERIOD_S, apc.CMD_FOR_S
STATE_MAX_AGE_S, STALE_WALK_S = apc.STATE_MAX_AGE_S, apc.STALE_WALK_S
STILL_GYRO = apc.STILL_GYRO
DEFAULT_HEAD = {"head_pitch": apc.DEFAULT_HEAD["head_pitch"], "head_yaw": 0.0}

COAST_M = 0.03          # m the stride carries on after a stop (approach notes: walk61 4-5 cm, the 2026-11-27 policy ~1.5)
# Forward speed while turning in place, as a share of the walking speed. As-built sim, S3 set, 2026-11-28
# (fetch_home_sim spin runs): 90 deg spins at 0.3 rad/s moved the trunk 0.08-0.12 m and 180 deg spins 0.11-0.20 m,
# forward on a small circle, about 0.022 m/s against 0.092 walking. The robot also walks forward in a turn (Shawn
# 2026-11-21 "右转会朝前走", walk_brain spin_boost); its share is not measured, so this sim share is the default.
SPIN_FWD_SHARE = 0.24
MAX_DT = 0.5           # s: a longer gap between rows counts as this much (a stalled log does not teleport the pose)
DONE_R = 0.12           # m: estimate this close to the start ends the walk (acceptance 0.25 leaves room for drift)
AIM_M = 0.05            # m: a burst stops once the estimate after the coast would be this close
BURST_M_MAX = 0.35      # m per burst at most (dead reckoning)
BURST_M_MIN = 0.10
BURST_MAX_S = 5.0
TURN_TOL = math.radians(20)    # heading error to the start beyond which a burst starts with a turn in place
FACE_TOL = math.radians(10)    # final heading error to the caller accepted
TURN_MAX_N = 4                 # in-place turns per target before accepting what it has
TURN_MAX_S = 12.0
TURN_CHECK_S, TURN_MIN_RATE = apc.TURN_CHECK_S, apc.TURN_MIN_RATE
LINE_RATE, WRONG_WAY_S, WRONG_WAY_RATE = apc.LINE_RATE, apc.WRONG_WAY_S, apc.WRONG_WAY_RATE
REST_S = 1.2            # standing after a stop before re-measuring
REST_MAX_S = 3.0        # ... at most, waiting for |gyro| under STILL_GYRO
LOOK_S = 1.5            # holding the look up before reporting done
# Face hold at the end (R20 with R7 and R21): after the look up, the face finder looks for this round's caller
# (caller_faces.pick_round_caller against the round's caller embedding) for SEEK_S; found: the head centres on that
# face and holds the gaze EYE_CONTACT_S (namecall's 5-10 s, R7), then drifts home (default head); 'unsure' or 'none'
# keeps facing the bearing with the look-up head. The head is steered from the commanded pose (fetch_home has no head
# history), so a frame counts only HEAD_SETTLE_S after the last head change.
SEEK_S = 3.0
EYE_CONTACT_S = (5.0, 10.0)    # namecall.EYE_CONTACT_S
FACE_GAIN = 0.6                # namecall.FACE_GAIN
FACE_DEADBAND = math.radians(2.0)   # namecall.FACE_DEADBAND
HEAD_SETTLE_S = 0.4
HEAD_YAW_CAP = 0.6             # namecall_look.LOOK_YAW_CAP: the S3 set trained head yaw to about +-0.6 rad
MAX_LEGS = 16
# Camera (home_vision): fixes and the caller in view
VERIFY_MAX = 3                 # turn-to-the-start-heading checks before accepting the estimate
VERIFY_HEADS = ({"head_pitch": 0.6, "head_yaw": 0.0}, {"head_pitch": 0.9, "head_yaw": 0.0}, dict(DEFAULT_HEAD))
VERIFY_HEAD_S = 1.5            # per head pose
FIX_HEAD_SETTLE_S = 0.5        # a frame counts this long after the head command changed
CALLER_STOP_M = 0.40           # stop this far from the caller's feet (configurable: --caller-stop)
CALLER_MATCH = math.radians(40)    # a person this close to the expected caller bearing is taken for the caller
CALLER_LOOK_S = 3.0            # standing look for the caller before walking home
CALLER_LOST_S = 2.0            # no sighting this long while walking to the caller: stand and look again
CALLER_LOST_MAX = 2
CALLER_WALK_MAX_S = 40.0
CALLER_MAX_AGE_S = 900.0
LOOK_PITCH = 1.1        # namecall.LOOK_PITCH (rad up); namecall FACE_PITCH caps it at 1.1
PITCH_UP_MAX = 1.1
PITCH_UP_MIN = 0.0      # only upward of the policy default


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Odometry:
    """Position of the trunk relative to the start spot, world (IMU yaw) frame, from the delivered command."""

    def __init__(self, v_real=None, vx_ref=VX, onset_s=apc.V_ONSET_S, coast_m=COAST_M, spin_fwd=None):
        self.v_real = apc.V_REAL if v_real is None else v_real
        self.spin_fwd = SPIN_FWD_SHARE * self.v_real if spin_fwd is None else spin_fwd
        self.vx_ref, self.onset_s, self.coast_m = vx_ref, onset_s, coast_m
        self.x = self.y = 0.0
        self.path = 0.0
        self.t = self.yaw = None
        self.step_t0 = None     # when the current walk command began
        self.v = 0.0            # speed used for the last interval
        self.coast_left = 0.0   # m of coast still to add

    def update(self, t, yaw, cmd, walking=True):
        if self.t is None:
            self.t, self.yaw = t, yaw
            return
        dt = min(max(0.0, t - self.t), MAX_DT)
        vx = vth = 0.0
        if walking and isinstance(cmd, dict) and cmd.get("mode") == "walk":
            vx = float(cmd.get("vx") or 0.0)
            vth = float(cmd.get("vtheta") or 0.0)
        heading = self.yaw + 0.5 * wrap(yaw - self.yaw)
        if abs(vx) <= 1e-3 and abs(vth) > 1e-3:   # turning in place walks forward on a small circle
            self.step_t0, self.coast_left = None, 0.0
            v = self.spin_fwd
            d = v * dt
        elif abs(vx) > 1e-3:
            if self.step_t0 is None:
                self.step_t0 = self.t
            v = self.v_real * vx / self.vx_ref * (0.5 if self.t - self.step_t0 < self.onset_s else 1.0)
            d = v * dt
            self.coast_left = self.coast_m * (1.0 if v >= 0 else -1.0) * min(1.0, abs(v) / self.v_real)
        else:
            self.step_t0 = None
            v = 0.0
            d = 0.0
            if self.coast_left:   # the stride rests within about a second: coast at the last speed until it is spent
                d = math.copysign(min(abs(self.coast_left), max(abs(self.v), 0.5 * self.v_real) * dt), self.coast_left)
                self.coast_left -= d
                if abs(self.coast_left) < 1e-4:
                    self.coast_left = 0.0
        if v and abs(vx) > 1e-3:
            self.v = v
        self.x += d * math.cos(heading)
        self.y += d * math.sin(heading)
        self.path += abs(d)
        self.t, self.yaw = t, yaw

    def dist(self):
        return math.hypot(self.x, self.y)

    def home_bearing(self):
        return math.atan2(-self.y, -self.x)

    def to_dict(self):
        return dict(x=round(self.x, 3), y=round(self.y, 3), path=round(self.path, 3),
                    yaw=None if self.yaw is None else round(self.yaw, 4))


def spin_shift(h0, dtheta, r):
    """Where an in-place turn of dtheta from heading h0 moves the trunk, turning forward on a circle of radius r."""
    s = 1.0 if dtheta >= 0 else -1.0
    return (s * r * (math.sin(h0 + dtheta) - math.sin(h0)), s * r * (math.cos(h0) - math.cos(h0 + dtheta)))


def caller_round(caller):
    if not isinstance(caller, dict):
        return None
    r = caller.get("round", caller.get("round_id"))
    return None if r is None else str(r)


def caller_ok(caller, start, now):
    """The R19 record is used only when it is this round's (R21): the round id saved at the mark, or, without round
    ids, written at or after the mark and not stale. start: the start record (t = mark time, round = round id or None)."""
    if not isinstance(caller, dict) or caller.get("bearing") is None or caller.get("t") is None:
        return False
    t = float(caller["t"])
    if now - t > CALLER_MAX_AGE_S:
        return False
    r0, r = start.get("round"), caller_round(caller)
    if r0 is not None and r is not None:
        return r == r0
    return t >= float(start["t"])


def face_target(odom, start, caller):
    """(heading rad, head pitch command, source) to end on."""
    if caller is not None:
        b = float(caller["bearing"])
        r = caller.get("range_m")
        if r:   # the caller's spot, seen from where the duck is now (the call was heard at the start spot)
            cx, cy = float(r) * math.cos(b), float(r) * math.sin(b)
            if math.hypot(cx - odom.x, cy - odom.y) > 0.2:
                b = math.atan2(cy - odom.y, cx - odom.x)
        up = caller.get("pitch", caller.get("head_pitch"))   # namecall_look writes head_pitch (rad up)
        up = LOOK_PITCH if up is None else float(up)
        src = "caller"
    else:
        b, up, src = float(start["yaw0"]), LOOK_PITCH, "start heading"
    up = min(PITCH_UP_MAX, max(PITCH_UP_MIN, up))
    return b, round(apc.DEFAULT_HEAD["head_pitch"] - up, 3), src


def for_s_stop(cmd):
    """walk_wired.for_s_stop of a command we wrote: what the brain writes back when its for_s runs out."""
    if not isinstance(cmd, dict) or cmd.get("mode") != "walk" or cmd.get("for_s") is None:
        return None
    stop = {"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0}
    if cmd.get("head"):
        stop["head"] = cmd["head"]
    return stop


def strip(cmd):
    return {k: v for k, v in cmd.items() if k != "quack"} if isinstance(cmd, dict) else cmd


def foreign(file_cmd, ours):
    """The control file holds somebody else's command (None: unreadable or not written yet, not foreign)."""
    if file_cmd is None or ours is None:
        return False
    f = strip(file_cmd)
    return f != strip(ours) and f != for_s_stop(ours)


class GoHome:
    """Controller; state, odometry feed, commands and the control-file reader are injected (robot, sim, tests).

    state() -> dict(t, mode, torque, yaw, ok, gyro) or None; send(cmd) writes the control file; read_cmd() -> the
    control file's command or None. The caller keeps odom updated with every brain row."""

    def __init__(self, odom, start, caller, state, send, read_cmd=lambda: None, now=time.time, log=print, max_s=90.0,
                 spring=FACE_SPRING, faces=None, rng=None, fix=None, people=None, caller_stop=CALLER_STOP_M):
        # faces(now) -> the face finder's newest result dict(t, faces=[...]) or None (robot: facefind.FaceFinder)
        self.faces_fn = faces
        # fix(now, since_t) -> a start-view fix attempt on the newest view captured at or after since_t: None (no new
        # view), or dict(accepted, x, y, ...) after the glue put it into odom (robot: home_vision.StartViews +
        # HomeFusion.fix). people(now, since_t) -> sightings of people since since_t: list of dict(t, xy_foot (foot
        # frame at capture), yaw (IMU at capture), cut, face) with face 'caller' / 'other' / None (pick_round_caller).
        self.fix_fn, self.people_fn, self.caller_stop = fix, people, caller_stop
        self.head_change_t = -1e9
        self.verified, self.verify_n, self.home_fix = False, 0, None
        self.fix_log = []
        self.caller_track = None
        self.caller_lost_n = 0
        self.went_to_caller = False
        import random
        self.rng = rng or random.Random()
        self.face_used_t, self.head_t = -1e9, -1e9
        self.face_check = None
        self.gaze_until = None
        self.odom, self.start, self.caller = odom, start, caller
        self.state_fn, self.send_fn, self.read_cmd, self.now, self.log = state, send, read_cmd, now, log
        self.max_s, self.spring = max_s, spring   # spring: how far an in-place turn carries on after its stop
        self.t0 = now()
        self.phase, self.t_phase = "start", self.t0
        self.cmd, self.cmd_t = None, -1e9
        self.result = None
        self.legs = 0
        self.turn_target = self.turn_next = self.turn_tol = None
        self.turn_n = 0
        self.spin_dir = self.spin_goal = self.spin_yaw0 = None
        self.burst_p0 = None
        self.walking = False
        self.walk_t0 = None
        self.stale_t = None
        self.yaws = collections.deque(maxlen=400)
        self.look_head = None
        self.goal_xy = (0.0, 0.0)
        self.face_src = None
        self.trace = []

    # --- output ----------------------------------------------------------------------------------------------
    def send(self, cmd, force=False):
        now = self.now()
        changed = cmd != self.cmd and (now - self.cmd_t >= 0.1 or self.cmd is None or
                                       any(self.cmd.get(k) != cmd.get(k) for k in ("mode", "vx")))
        if force or changed or now - self.cmd_t >= CMD_PERIOD_S:
            if (self.cmd or {}).get("head") != cmd.get("head"):
                self.head_change_t = now
            self.send_fn(cmd)
            self.cmd, self.cmd_t = cmd, now

    def stand(self, head=None):
        stop = self.walking
        self.walking, self.walk_t0 = False, None
        self.send({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0, "head": dict(head or DEFAULT_HEAD)}, force=stop)

    def walk(self, vx, vth):
        if not self.walking:
            self.walking, self.walk_t0 = True, self.now()
            self.yaws.clear()
        self.send({"mode": "walk", "vx": vx, "vy": 0.0, "vtheta": round(vth, 3), "for_s": CMD_FOR_S,
                   "head": dict(DEFAULT_HEAD)})

    def enter(self, phase, why=""):
        self.log(f"[{self.now() - self.t0:6.1f}] {self.phase} -> {phase}{': ' + why if why else ''}")
        self.trace.append(dict(t=round(self.now() - self.t0, 2), phase=phase, why=why, **self.odom.to_dict()))
        self.phase, self.t_phase = phase, self.now()

    def finish(self, ok, why, stop=True, **kw):
        self.result = dict(ok=ok, why=why, dist_m=round(self.odom.dist(), 3), legs=self.legs,
                           s=round(self.now() - self.t0, 1), face=self.face_src, **self.odom.to_dict(), **kw)
        if self.fix_fn is not None or self.people_fn is not None:
            self.result.update(home_fix=self.home_fix, fix_tries=len(self.fix_log),
                               fix_accepted=sum(1 for f in self.fix_log if f.get("accepted")),
                               went_to_caller=self.went_to_caller)
        if stop:
            self.walking = True   # forces the zero command out at once
            self.stand(self.look_head)
        self.walking = False
        self.enter("done" if ok else "failed", why)

    # --- checks ----------------------------------------------------------------------------------------------
    def turn_check(self, st, turn):
        """The IMU must follow: an in-place turn shows its direction, a straight walk holds the line."""
        y = st["yaw"] if not self.yaws else self.yaws[-1][1] + wrap(st["yaw"] - self.yaws[-1][1])
        self.yaws.append((st["t"], y))

        def rate(span):
            if self.yaws[0][0] > self.yaws[-1][0] - span:
                return None
            pts = [p for p in self.yaws if p[0] >= self.yaws[-1][0] - span]
            mt, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            den = sum((p[0] - mt) ** 2 for p in pts)
            return sum((p[0] - mt) * (p[1] - my) for p in pts) / den if den > 0 else None
        w = rate(WRONG_WAY_S)
        if w is not None:
            if turn and turn * w < -WRONG_WAY_RATE:
                return f"turning the wrong way: {math.degrees(w):+.0f} deg/s"
            if not turn and abs(w) > LINE_RATE:
                return f"not holding the line: {math.degrees(w):+.0f} deg/s on a straight walk"
        if turn:
            w = rate(TURN_CHECK_S)
            if w is not None and turn * w < TURN_MIN_RATE:
                return f"not following the in-place turn: {math.degrees(w):+.1f} deg/s over {TURN_CHECK_S} s"
        return None

    # --- the machine -----------------------------------------------------------------------------------------
    def step(self):
        if self.phase in ("done", "failed"):
            return
        now = self.now()
        st = self.state_fn()
        if st is None or now - st["t"] > STATE_MAX_AGE_S:
            if self.walking or now - self.t_phase > 3.0:
                self.finish(False, "no fresh walk_wired state")
            return
        if not st.get("torque", True):
            self.finish(False, "torque is off", stop=False)
            return
        if st["mode"] != "walk":
            self.finish(False, f"walk_wired is in {st['mode']} mode (a guard, a grip or a manual command)", stop=False)
            return
        if foreign(self.read_cmd(), self.cmd):
            self.finish(False, "control file taken by another program (app Stop or drive)", stop=False)
            return
        if not st.get("ok", True):
            self.stale_t = self.stale_t or now
            if self.walking and now - self.stale_t > STALE_WALK_S:
                self.finish(False, f"walk_wired state stale for {now - self.stale_t:.1f} s while walking")
            elif not self.walking and now - self.stale_t > 8.0:
                self.finish(False, "walk_wired state stale for 8 s")
            elif self.walking:
                pass
            else:
                self.stand(self.look_head)
            return
        self.stale_t = None
        if now - self.t0 > self.max_s:
            self.finish(False, f"time limit {self.max_s} s")
            return
        getattr(self, "p_" + self.phase)(st, now)

    def p_start(self, st, now):
        self.stand()
        self.enter("rest", f"start {self.odom.to_dict()}, {self.odom.dist():.2f} m from the start spot")
        self.rest_next = "caller_turn" if (self.people_fn is not None and self.caller is not None) else "plan"

    def p_rest(self, st, now):
        self.stand(self.look_head)
        w = math.sqrt(sum(g * g for g in st["gyro"])) if st.get("gyro") is not None else 0.0
        el = now - self.t_phase
        if el >= REST_S and (w < STILL_GYRO or el >= REST_MAX_S):
            nxt = self.rest_next
            if nxt == "plan":
                self.try_fix(now, self.t_phase + FIX_HEAD_SETTLE_S)
            self.enter(nxt)
            if nxt in ("turn_check", "caller_turn"):
                getattr(self, "p_" + nxt)(st, now)

    # --- camera: start-view fixes ----------------------------------------------------------------------------
    def try_fix(self, now, since_t):
        """One fix attempt on the newest view taken standing (since_t: after the stop and the head settled)."""
        if self.fix_fn is None:
            return None
        f = self.fix_fn(now, max(since_t, self.head_change_t + FIX_HEAD_SETTLE_S))
        if f is not None:
            self.fix_log.append(f)
            if f.get("accepted"):
                self.log(f"[{now - self.t0:6.1f}] start-view fix ({f.get('x'):+.3f}, {f.get('y'):+.3f}) m, "
                         f"{f.get('inliers')} inliers {f.get('why') or ''}")
        return f

    # --- the caller in view ----------------------------------------------------------------------------------
    def caller_expected(self):
        """World (start-spot frame) spot of this round's caller, or None; with range unknown, a point 1.5 m out on the
        stored bearing (only its direction is used then)."""
        b = float(self.caller["bearing"])
        r = float(self.caller.get("range_m") or 1.5)
        return r * math.cos(b), r * math.sin(b)

    def p_caller_turn(self, st, now):
        cx, cy = self.caller_expected()
        b = math.atan2(cy - self.odom.y, cx - self.odom.x)
        self.begin_turn(b, TURN_TOL, "caller_look", f"turn to this round's caller ({math.degrees(b):+.0f} deg world)")

    def caller_sightings(self, now, since_t, st):
        """This round's caller among the people seen since since_t: (world xy, sighting) list. A face that is another
        person ('other') rules a sighting out; 'caller' rules it in whatever its bearing; else the bearing must be
        within CALLER_MATCH of the expected one (or of the track once there is one)."""
        out = []
        for s in self.people_fn(now, since_t) or []:
            if s.get("face") == "other":
                continue
            c, si = math.cos(s["yaw"]), math.sin(s["yaw"])
            x, y = s["xy_foot"]
            # the trunk at capture: the current estimate is close enough for the gate (a person stands 0.4-3 m away)
            wx, wy = self.odom.x + c * x - si * y, self.odom.y + si * x + c * y
            ref = self.caller_track_xy() or self.caller_expected()
            db = wrap(math.atan2(wy - self.odom.y, wx - self.odom.x) - math.atan2(ref[1] - self.odom.y, ref[0] - self.odom.x))
            if s.get("face") == "caller" or abs(db) <= CALLER_MATCH:
                out.append(((wx, wy), s))
        return out

    def caller_track_xy(self):
        if self.caller_track is None:
            return None
        e = self.caller_track.estimate()
        if e is None:
            return None
        c, s = math.cos(self.odom.yaw or 0.0), math.sin(self.odom.yaw or 0.0)
        return self.odom.x + c * e[0] - s * e[1], self.odom.y + s * e[0] + c * e[1]

    def caller_feed(self, st, now, since_t):
        """Predict the caller track with this tick's IMU yaw and command, update it with new sightings; the newest
        sighting time or None."""
        import ball_fusion
        import home_vision
        if self.caller_track is None:   # a standing person: ball_fusion without the ball's drift and kick terms
            self.caller_track = home_vision.static_target(ball_fusion)()
        tr = self.caller_track
        tr.predict(st["t"], st["yaw"], cmd=self.cmd if self.walking else None)
        newest = None
        for _, s in self.caller_sightings(now, since_t, st):
            tr.update(s["t"], s["xy_foot"], dict(cut=bool(s.get("cut")), walking=self.walking))
            newest = max(newest or -1e18, s["t"])
        return newest

    def p_caller_look(self, st, now):
        self.stand()
        seen = self.caller_feed(st, now, max(self.t_phase, self.head_change_t) + FIX_HEAD_SETTLE_S)
        if seen is not None and self.caller_track.estimate() is not None:
            self.caller_seen_t = seen
            self.went_to_caller = True
            self.enter("caller_walk", f"this round's caller in view at {self.caller_range():.2f} m: walk to them")
            return
        if now - self.t_phase >= CALLER_LOOK_S:
            self.caller_track = None
            self.enter("rest", "this round's caller not in view: walk to the start spot")
            self.rest_next = "plan"

    def caller_range(self):
        e = self.caller_track.estimate()
        return math.hypot(e[0], e[1])

    def p_caller_walk(self, st, now):
        if self.walking:
            why = self.turn_check(st, 0)
            if why:
                self.finish(False, why)
                return
        seen = self.caller_feed(st, now, self.caller_seen_t + 1e-6)
        if seen is not None:
            self.caller_seen_t = seen
        e = self.caller_track.estimate()
        r, b = math.hypot(e[0], e[1]), math.atan2(e[1], e[0])
        why = None
        if r <= self.caller_stop + COAST_M:
            why = f"{r:.2f} m from the caller: stop"
        elif now - self.caller_seen_t > CALLER_LOST_S:
            why = "caller lost"
        elif abs(b) > math.radians(60):
            why = f"caller {math.degrees(b):+.0f} deg off: stop and turn"
        elif now - self.t_phase > CALLER_WALK_MAX_S:
            why = "caller walk time limit"
        if why is None:
            vth = max(-VTH_ARC, min(VTH_ARC, K_TURN * b))
            self.walk(VX, 0.0 if abs(b) < apc.BEARING_DEAD else vth)
            return
        self.stand()
        if why.endswith("stop"):
            self.caller_done(st, now, r)
            return
        if why == "caller lost":
            self.caller_lost_n += 1
            if self.caller_lost_n > CALLER_LOST_MAX:
                self.caller_track = None
                self.enter("rest", f"caller lost {self.caller_lost_n} times: walk to the start spot")
                self.rest_next = "plan"
                return
        self.enter("rest", why)
        self.rest_next = "caller_turn_track"

    def p_caller_turn_track(self, st, now):
        xy = self.caller_track_xy()
        if xy is None:
            self.enter("caller_look", "look for the caller again")
            return
        self.begin_turn(math.atan2(xy[1] - self.odom.y, xy[0] - self.odom.x), TURN_TOL, "caller_look", "face the caller track")

    def caller_done(self, st, now, r):
        """At the caller: face their feet and look up (the face hold centres on the face)."""
        xy = self.caller_track_xy()
        self.caller_face_xy = xy
        up = PITCH_UP_MAX   # a standing person at 0.4 m is far above the namecall pitch cap: look as high as allowed
        self.face_src, self.look_pitch = "caller in view", round(apc.DEFAULT_HEAD["head_pitch"] - up, 3)
        self.begin_turn(math.atan2(xy[1] - self.odom.y, xy[0] - self.odom.x), FACE_TOL, "look",
                        f"{r:.2f} m from this round's caller: face them and look up")

    def face_goal(self):
        xy = getattr(self, "caller_face_xy", None)
        if xy is not None:
            return math.atan2(xy[1] - self.odom.y, xy[0] - self.odom.x)
        return face_target(self.odom, self.start, self.caller)[0]

    def p_verify(self, st, now):
        """Facing the start heading near the start spot: a fix from one of VERIFY_HEADS decides."""
        k = int((now - self.t_phase) // VERIFY_HEAD_S)
        if k >= len(VERIFY_HEADS):
            self.verified = True
            self.home_fix = None
            self.enter("plan", "no start-view fix facing the start heading: home on command, IMU and VO only")
            return
        head = VERIFY_HEADS[k]
        self.stand(head)
        f = self.try_fix(now, self.t_phase)
        if f is not None and f.get("accepted"):
            d = math.hypot(f["x"], f["y"])
            self.home_fix = dict(x=f["x"], y=f["y"], dist_m=round(d, 3), inliers=f.get("inliers"))
            self.verified = d <= DONE_R + 0.03 or self.verify_n >= VERIFY_MAX
            self.enter("plan", f"start-view fix {d:.2f} m from the start" + ("" if self.verified else ": walk the rest"))

    def goal(self):
        """The spot to walk to: the start spot less the shift of the final turn to the caller (an in-place turn walks
        forward on a small circle, SPIN_FWD_SHARE), so that turn ends on the start spot."""
        r = self.odom.spin_fwd / VTH_SPIN
        o = Odometry(v_real=self.odom.v_real, spin_fwd=self.odom.spin_fwd)
        b, _, _ = face_target(o, self.start, self.caller)   # seen from the start spot
        gx = gy = 0.0
        for _ in range(3):
            h = math.atan2(gy - self.odom.y, gx - self.odom.x) if math.hypot(gx - self.odom.x, gy - self.odom.y) > 0.05 \
                else (self.odom.yaw or 0.0)
            dx, dy = spin_shift(h, wrap(b - h), r)
            gx, gy = -dx, -dy
        return gx, gy

    def to_goal(self):
        gx, gy = self.goal_xy
        return math.hypot(gx - self.odom.x, gy - self.odom.y), math.atan2(gy - self.odom.y, gx - self.odom.x)

    def p_plan(self, st, now):
        self.goal_xy = self.goal()
        d, gb = self.to_goal()
        if self.verified and self.home_fix is not None and self.odom.dist() <= DONE_R + 0.03:
            d = 0.0   # a start-view fix just put the trunk on the start spot: no allowance for the final turn now
        if d <= DONE_R and self.fix_fn is not None and not self.verified and self.verify_n < VERIFY_MAX:
            self.verify_n += 1
            self.begin_turn(float(self.start["yaw0"]), TURN_TOL, "verify",
                            f"{d:.2f} m from the start on the estimate: face the start heading for a start-view fix")
            return
        if d <= DONE_R:
            b, hp, src = face_target(self.odom, self.start, self.caller)
            self.face_src, self.look_pitch = src, hp
            self.begin_turn(b, FACE_TOL, "look", f"at the start spot ({d:.2f} m): face the {src}")
            return
        self.legs += 1
        if self.legs > MAX_LEGS:
            self.finish(False, f"not back after {MAX_LEGS} legs ({d:.2f} m left)")
            return
        err = wrap(gb - st["yaw"])
        if abs(err) > TURN_TOL:
            self.begin_turn(gb, TURN_TOL, "plan",
                            f"{d:.2f} m from the start, bearing {math.degrees(err):+.0f} deg: turn in place")
            return
        self.burst_p0 = self.odom.path
        self.burst_len = min(BURST_M_MAX, max(BURST_M_MIN, d - AIM_M - COAST_M))
        self.enter("walk", f"{d:.2f} m to ({self.goal_xy[0]:+.2f}, {self.goal_xy[1]:+.2f}), bearing "
                           f"{math.degrees(err):+.0f} deg: burst {self.burst_len:.2f} m")

    def begin_turn(self, target, tol, nxt, why):
        self.turn_target, self.turn_tol, self.turn_next, self.turn_n = target, tol, nxt, 0
        self.enter("turn_check", why)
        self.p_turn_check(None, self.now())

    def p_turn_check(self, st, now):
        st = st or self.state_fn()
        if self.turn_next == "look":   # the turn itself moves the duck: the caller's spot is re-aimed from where it is
            self.turn_target = self.face_goal()
        err = wrap(self.turn_target - st["yaw"])
        if abs(err) <= self.turn_tol or self.turn_n >= TURN_MAX_N:
            self.enter(self.turn_next, f"heading error {math.degrees(err):+.0f} deg after {self.turn_n} turns")
            if self.turn_next == "look":
                self.look_head = {"head_pitch": self.look_pitch, "head_yaw": 0.0}
                self.final_err = err
            return
        self.turn_n += 1
        self.spin_dir = 1 if err > 0 else -1
        self.spin_goal = max(abs(err) - self.spring, 0.6 * abs(err))
        self.spin_yaw0 = st["yaw"]
        self.enter("spin", f"turn {math.degrees(err):+.0f} deg (stop at {math.degrees(self.spin_goal):.0f})")

    def p_spin(self, st, now):
        if self.walking:
            why = self.turn_check(st, self.spin_dir)
            if why:
                self.finish(False, why)
                return
        turned = self.spin_dir * wrap(st["yaw"] - self.spin_yaw0)
        if turned >= self.spin_goal or now - self.t_phase > TURN_MAX_S:
            self.stand(self.look_head)
            self.rest_next = "turn_check"
            self.enter("rest", f"turned {math.degrees(turned):+.0f} deg")
            return
        self.walk(0.0, self.spin_dir * VTH_SPIN)

    def p_walk(self, st, now):
        if self.walking:
            why = self.turn_check(st, 0)
            if why:
                self.finish(False, why)
                return
        d, gb = self.to_goal()
        err = wrap(gb - st["yaw"])
        walked = self.odom.path - self.burst_p0
        why = None
        if d <= AIM_M + COAST_M:
            why = f"{d:.2f} m left: stop"
        elif abs(err) > math.radians(90):
            why = f"start spot behind ({math.degrees(err):+.0f} deg): stop"
        elif walked >= self.burst_len:
            why = f"burst {walked:.2f} m done, {d:.2f} m left"
        elif now - self.t_phase > BURST_MAX_S:
            why = f"burst time {BURST_MAX_S} s"
        if why:
            self.stand()
            self.rest_next = "plan"
            self.enter("rest", why)
            return
        vth = max(-VTH_ARC, min(VTH_ARC, K_TURN * err))
        if abs(err) < apc.BEARING_DEAD:
            vth = 0.0
        self.walk(VX, vth)

    def p_look(self, st, now):
        self.stand(self.look_head)
        if now - self.t_phase >= LOOK_S:
            self.face_err = wrap(self.turn_target - st["yaw"])
            emb = (self.caller or {}).get("embedding")
            if self.faces_fn is None or emb is None:
                self.face_check = dict(status="skipped", why="no face finder" if self.faces_fn is None else
                                       ("no caller for this round" if self.caller is None else "no caller embedding"))
                self.end_facing()
                return
            self.face_check = dict(status="none", score=None, scores=[])
            self.enter("seek", f"look for this round's caller face for {SEEK_S} s")

    def end_facing(self):
        self.finish(True, f"home, facing the {self.face_src}", stop=False, face_err_deg=round(math.degrees(self.face_err), 1),
                    head_pitch=self.look_pitch, face_check=self.face_check)

    def new_face_frame(self, now):
        """The finder's newest frame when it is new and was captured after the head settled, else None."""
        fr = self.faces_fn(now)
        if not fr or fr.get("t") is None or fr["t"] <= self.face_used_t or fr["t"] < self.head_t + HEAD_SETTLE_S:
            return None
        self.face_used_t = fr["t"]
        return fr

    def aim_face(self, face, now):
        """Centre the head on a face (yaw_err + right, pitch_err + up; head_yaw + left, head_pitch command - = up)."""
        h = self.look_head
        yaw = h["head_yaw"] - FACE_GAIN * float(face["yaw_err"])
        pitch = h["head_pitch"] - FACE_GAIN * float(face["pitch_err"])
        if abs(yaw - h["head_yaw"]) < FACE_DEADBAND and abs(pitch - h["head_pitch"]) < FACE_DEADBAND:
            return
        yaw = max(-HEAD_YAW_CAP, min(HEAD_YAW_CAP, yaw))
        lo = apc.DEFAULT_HEAD["head_pitch"] - PITCH_UP_MAX
        pitch = max(lo, min(apc.DEFAULT_HEAD["head_pitch"], pitch))
        self.look_head = {"head_pitch": round(pitch, 3), "head_yaw": round(yaw, 3)}
        self.head_t = now

    def p_seek(self, st, now):
        self.stand(self.look_head)
        fr = self.new_face_frame(now)
        if fr is not None:
            pk = pick_round_caller(fr.get("faces") or [], self.caller["embedding"])
            self.face_check = dict(status=pk["status"], score=pk["score"], scores=pk["scores"])
            if pk["status"] == "caller":
                self.aim_face(pk["face"], now)
                self.gaze_s = round(float(self.rng.uniform(*EYE_CONTACT_S)), 2)
                self.gaze_until = now + self.gaze_s
                self.face_check["gaze_s"] = self.gaze_s
                self.enter("gaze", f"this round's caller in view (score {pk['score']}): hold the gaze {self.gaze_s} s")
                return
        if now - self.t_phase >= SEEK_S:
            self.end_facing()

    def p_gaze(self, st, now):
        self.stand(self.look_head)
        fr = self.new_face_frame(now)
        if fr is not None:
            pk = pick_round_caller(fr.get("faces") or [], self.caller["embedding"])
            if pk["status"] == "caller":   # follow the caller; another face, unsure or nobody: the head stays
                self.aim_face(pk["face"], now)
        if now >= self.gaze_until:
            self.look_head = dict(DEFAULT_HEAD)   # eye contact over: the head drifts home (stand(look_head) in finish)
            self.finish(True, f"home, looked at this round's caller {self.gaze_s} s, head home", stop=True,
                        face_err_deg=round(math.degrees(self.face_err), 1), head_pitch=self.look_pitch,
                        face_check=self.face_check)


# --- robot side --------------------------------------------------------------------------------------------------
def row_state(row):
    st = apc.parse_state(row)
    st["cmd"] = row.get("cmd")
    st["acc"], st["quat_raw"] = row.get("acc"), row.get("quat")   # raw BNO085 accel + quaternion (ball_fusion acc)
    return st


class LogFollower:
    """The brain log from a byte offset, row by row, each row fed to the odometry; the newest state kept."""

    def __init__(self, path, offset, odom):
        self.f = open(path, "rb")
        self.f.seek(offset)
        self.odom, self.buf, self.last, self.rows = odom, b"", None, 0
        self.hist = collections.deque(maxlen=150)   # 3 s of rows for the frame-time lookup
        self.walked = False                         # a walk command (vx or vtheta) seen since the offset

    def feed(self, st):
        walking = st["mode"] == "walk" and bool(st.get("torque", True))
        if getattr(self.odom, "source", None) == "fusion":   # the IMU acceleration and the legs go in too
            self.odom.update(st["t"], st["yaw"], st.get("cmd"), walking=walking, st=st)
        else:
            self.odom.update(st["t"], st["yaw"], st.get("cmd"), walking=walking)
        c = st.get("cmd")
        if isinstance(c, dict) and (abs(float(c.get("vx") or 0)) > 1e-3 or abs(float(c.get("vtheta") or 0)) > 1e-3):
            self.walked = True
        self.last = st
        self.hist.append(st)
        self.rows += 1

    def at(self, t):
        return min(self.hist, key=lambda r: abs(r["t"] - t)) if self.hist else None

    def offset(self):
        return self.f.tell() - len(self.buf)

    def poll(self):
        while True:
            chunk = self.f.read(1 << 16)
            if not chunk:
                break
            self.buf += chunk
            *lines, self.buf = self.buf.split(b"\n")
            for ln in lines:
                try:
                    self.feed(row_state(json.loads(ln)))
                except (ValueError, KeyError, TypeError):
                    continue
            if len(chunk) < (1 << 16):
                break

    def latest(self):
        self.poll()
        return self.last


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_caller(path=CALLER_FILE):
    """namecall_look.read_caller when it exists (R19, another session), else the file as written."""
    try:
        from namecall_look import read_caller as rc
        return rc(path=path)
    except (ImportError, AttributeError):
        return read_json(path)


def read_round(path=CALLER_FILE):
    """namecall_look.read_round (R21: the current round's record, caller or not), else the file as written."""
    try:
        from namecall_look import read_round as rr
        return rr(path=path)
    except (ImportError, AttributeError):
        return read_json(path)


def pick_round_caller(faces, caller_embedding):
    from caller_faces import pick_round_caller as prc
    return prc(faces, caller_embedding)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def last_row(path):
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 65536))
        lines = f.read().split(b"\n")
    for ln in reversed(lines):
        try:
            return row_state(json.loads(ln)), size
        except (ValueError, KeyError, TypeError):
            continue
    return None, size


def open_follower(start, log_path, v_real=None, odom=None, offset=None):
    """LogFollower from the mark (or a later offset) feeding odom: by default the fusion seeded at the mark with the
    start spot under the trunk (command x speed and IMU only until the camera adds to it)."""
    if os.path.realpath(log_path) != os.path.realpath(start["log"]):
        sys.exit(f"brain log changed since --mark-start ({start['log']} -> {log_path}): the pose is lost")
    if os.path.getsize(log_path) < start["offset"]:
        sys.exit("brain log shorter than at --mark-start: the pose is lost")
    if odom is None:
        import home_vision
        odom = home_vision.HomeFusion()
        odom.seed(start.get("row_t", start["t"]), start["yaw0"])
    fol = LogFollower(log_path, start["offset"] if offset is None else offset, odom)
    fol.poll()
    return odom, fol


TRACK_FILE = "/tmp/duck_fetch_track.json"
TRACK_STOP = "/tmp/duck_fetch_track.stop"
VIEWS_FILE = "/tmp/duck_fetch_start_views.npz"
VIEW_PERIOD_S = 0.2       # floor views at most 5 per second (A7Z cost: home_vision notes)
FIX_PERIOD_S = 0.5        # start-view fix attempts at most 2 per second
TRACK_FRESH_S = 3.0


class Vision:
    """Robot side of the camera: newest frames (a7z_cam via approach.ShmCamera.latest -> (img, t, idx)), the brain
    state at each frame (state_at), floor views -> VO steps into the fusion, start views, fixes, people.

    frames() -> (img, t, idx) or None; state_at(t) -> brain state dict nearest t; finder: facefind.FaceFinder with
    person=True or None; caller_emb: this round's caller embedding or None."""

    def __init__(self, kin, fusion, starts, frames, state_at, finder=None, caller_emb=None, keep_starts=None,
                 period_s=VIEW_PERIOD_S):
        import home_vision as hv
        self.hv, self.kin, self.fusion, self.starts = hv, kin, fusion, starts
        self.frames, self.state_at, self.finder, self.caller_emb = frames, state_at, finder, caller_emb
        self.keep_starts = keep_starts or (lambda: False)
        self.tv = None
        self.fo = hv.FloorOdometry()
        self.last_idx, self.last_view_t, self.view = None, -1e9, None
        self.fix_t, self.fix_view_t = -1e9, -1e9
        self.ms = collections.deque(maxlen=200)
        self.vo_steps = 0

    def poll(self, now):
        fr = self.frames()
        if fr is None or fr[2] == self.last_idx or fr[1] - self.last_view_t < VIEW_PERIOD_S - 0.02:
            return None
        img, t, idx = fr
        st = self.state_at(t + self.hv.STAMP_TO_STATE_S)
        if st is None:
            return None
        if self.tv is None:
            self.tv = self.hv.TopView(self.kin, img.shape[1], img.shape[0])
        t0 = time.perf_counter()
        keep = self.keep_starts()
        v = self.hv.FloorView(self.tv, img, dict(st, t=t), t=t, keep_top=keep)
        prev = self.fo.key is not None and (self.fo.x, self.fo.y)
        pt = self.view.t if self.view is not None else None
        r = self.fo.add(v)
        if r is not None and prev and pt is not None:
            dp = np.array([self.fo.x - prev[0], self.fo.y - prev[1]])
            self.fusion.vo(v.t - pt, self.hv.rot(-v.yaw) @ dp)
            self.vo_steps += 1
        if keep and self.starts.add(v):
            self.starts_changed = True
        self.ms.append((time.perf_counter() - t0) * 1000.0)
        self.last_idx, self.last_view_t, self.view = idx, t, v
        return v

    def fix(self, now, since_t):
        v = self.view
        if v is None or v.t < since_t or v.t <= self.fix_view_t or now - self.fix_t < FIX_PERIOD_S or not self.starts.views:
            return None
        self.fix_t, self.fix_view_t = now, v.t
        f = self.starts.fix(v)
        if f is None:
            return dict(accepted=False, why="start views not matched", t=v.t)
        res = self.fusion.fix(v.t, (f["x"], f["y"]), v.yaw, inliers=f["inliers"], which=f["which"])
        return dict(res, x=round(f["x"], 3), y=round(f["y"], 3), inliers=f["inliers"], t=v.t)

    def people(self, now, since_t):
        """Person boxes (feet on the floor) and, with this round's caller embedding, the caller's face (range from its
        size) seen since since_t."""
        out = []
        if self.finder is None:
            return out
        self.finder.wake(2.0)
        pr = self.finder.latest_person(now)
        if pr and pr.get("t", -1e9) >= since_t:
            st = self.state_at(pr["t"] + self.hv.STAMP_TO_STATE_S)
            for p in (pr.get("people") or [])[:3]:
                g = st and self.hv.person_floor(self.kin, p, st)
                if g:
                    out.append(dict(t=pr["t"], xy_foot=(g["x"], g["y"]), yaw=st["yaw"], cut=g["feet_cut"], face=None))
        fr = self.finder.latest(now)
        if fr and fr.get("t", -1e9) >= since_t and self.caller_emb is not None:
            pk = pick_round_caller(fr.get("faces") or [], self.caller_emb)
            st = self.state_at(fr["t"] + self.hv.STAMP_TO_STATE_S)
            if pk["status"] == "caller" and st:
                from namecall_look import face_range_m
                rng, _ = face_range_m(pk["face"])
                if rng:
                    b = float(st["q"].get("head_yaw", 0.0)) - float(pk["face"]["yaw_err"])
                    out.append(dict(t=fr["t"], xy_foot=(rng * math.cos(b), rng * math.sin(b)), yaw=st["yaw"], cut=False,
                                    face="caller"))
            elif pk["status"] == "none" and any(s is not None for s in pk["scores"]):
                for o in out:   # faces in view, none is this round's caller: the people seen are others
                    if o["face"] is None and abs(o["t"] - fr["t"]) < 0.6:
                        o["face"] = "other"
        return out

    def cost(self):
        return None if not self.ms else dict(view_ms_p50=round(float(np.median(self.ms)), 1),
                                             view_ms_p90=round(float(np.percentile(self.ms, 90)), 1), n=len(self.ms))


def track(start, log_path, a):
    """--track: start views before the first walk command, the fusion with the camera through the fetch."""
    import home_vision
    from duck_kin import DuckKin
    try:
        os.remove(TRACK_STOP)
    except FileNotFoundError:
        pass
    odom, fol = open_follower(start, log_path)
    cam = apc.ShmCamera()
    starts = home_vision.StartViews()
    vis = Vision(DuckKin(), odom, starts, cam.latest, fol.at, keep_starts=lambda: not fol.walked)
    t_end, t_write, n_saved = time.time() + a.max_s, 0.0, 0
    try:
        while time.time() < t_end and not os.path.exists(TRACK_STOP):
            fol.poll()
            vis.poll(time.time())
            if len(starts.views) != n_saved:
                starts.save(a.views_file)
                n_saved = len(starts.views)
            if time.time() - t_write >= 0.5:
                write_json(a.track_file, dict(start_t=start["t"], wall_t=time.time(), offset=fol.offset(),
                                              fusion=odom.state(), pose=odom.to_dict(), start_views=n_saved,
                                              views_file=a.views_file, walked=fol.walked, cost=vis.cost()))
                t_write = time.time()
            time.sleep(0.03)
    finally:
        cam.close()
    print(json.dumps(dict(pose=odom.to_dict(), start_views=n_saved, cost=vis.cost())))


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if any(x == "--exam" or x.startswith("--exam=") for x in args):
        import e2e_exam   # the fetch exam (battery-walk stage E0R/E1): --exam e2e10 --route today|e2e
        return e2e_exam.main(args)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--mark-start", action="store_true")
    g.add_argument("--where", action="store_true")
    g.add_argument("--go-home", action="store_true")
    g.add_argument("--track", action="store_true")
    ap.add_argument("--track-file", default=TRACK_FILE)
    ap.add_argument("--views-file", default=VIEWS_FILE)
    ap.add_argument("--caller-stop", type=float, default=CALLER_STOP_M, help="m from the caller's feet to stop at")
    ap.add_argument("--no-camera", action="store_true",
                    help="no camera on the return (command, IMU and the tracker's state only): a test mode")
    ap.add_argument("--cmd", default=CMD_FILE)
    ap.add_argument("--log", default=None, help="walk_wired log (default: the running walk_wired's)")
    ap.add_argument("--start-file", default=START_FILE)
    ap.add_argument("--caller-file", default=CALLER_FILE)
    ap.add_argument("--v-real", type=float, default=None, help="m/s at vx 0.25 (default approach.V_REAL)")
    ap.add_argument("--max-s", type=float, default=90.0, help="walking time limit (the end face hold adds its own)")
    ap.add_argument("--no-face", action="store_true", help="no face finder at the end: face the bearing only")
    a = ap.parse_args(argv)
    log_path = a.log or apc.find_log()
    if not log_path:
        sys.exit("no walk_wired log found: start the brain from the app first")
    if a.mark_start:
        st, size = last_row(log_path)
        if st is None:
            sys.exit("no brain row to mark from")
        # t: the round's start on the A7Z clock (the caller record's t is time.time() there too); round: the caller
        # file's round id when it has one (another session adds it), so a go-home uses only this round's caller
        # read_round, not read_caller: at the mark the round's record usually still says caller false (no face
        # lock yet), and read_caller returns None for it, which would lose the round id
        rec = dict(t=time.time(), row_t=st["t"], yaw0=st["yaw"], log=os.path.realpath(log_path), offset=size,
                   round=caller_round(read_round(a.caller_file)))
        write_json(a.start_file, rec)
        print(json.dumps(rec))
        return
    start = read_json(a.start_file)
    if not start:
        sys.exit(f"no start pose in {a.start_file}: run --mark-start before the fetch")
    if a.track:
        track(start, log_path, a)
        return
    import home_vision
    tr = read_json(a.track_file)
    if tr and tr.get("start_t") == start["t"] and tr.get("fusion") and time.time() - float(tr.get("wall_t", 0)) < TRACK_FRESH_S:
        fz = tr["fusion"]
        odom = home_vision.HomeFusion()
        odom.seed(fz["t"], fz["yaw"], fz["start_xy_foot"], np.array(fz["cov"]))
        odom.path = float(fz.get("path") or 0.0)
        if not a.where:
            write_json(TRACK_STOP, dict(t=time.time()))   # the return takes over the camera work
        odom, fol = open_follower(start, log_path, odom=odom, offset=int(tr["offset"]))
        pose_src = f"tracker (camera on the way out, {fz.get('n_vo')} VO steps)"
    else:
        odom, fol = open_follower(start, log_path)
        pose_src = "mark replay: command x speed and IMU only on the way out (no fresh --track state)"
    if a.where:
        print(json.dumps(dict(odom.to_dict(), dist_m=round(odom.dist(), 3), rows=fol.rows, source=pose_src)))
        return
    print(f"pose: {pose_src}: {odom.to_dict()}", flush=True)
    caller = read_caller(a.caller_file)
    caller = caller if caller_ok(caller, start, time.time()) else None
    print(f"caller: {'this round (' + str(caller_round(caller) or 't ' + str(caller['t'])) + ')' if caller else 'none for this round: facing the start heading'}", flush=True)
    finder, faces_fn = None, None
    if caller is not None and not (a.no_face and a.no_camera):
        try:   # loaded now (on demand: idle until woken) so it is ready without a load pause later
            from facefind import FaceFinder
            finder = FaceFinder(person=not a.no_camera, on_demand=True).start()

            if caller.get("embedding") is not None and not a.no_face:
                def faces_fn(now):
                    finder.wake(2.0)
                    if finder.embed_left <= 0:
                        finder.want_embedding(1000)   # every frame of the seek and gaze embeds its faces
                    return finder.latest(now)
        except Exception as e:   # noqa: BLE001 - no camera or models: the return still faces the bearing
            finder, faces_fn = None, None
            print(f"face finder not started: {e!r}", flush=True)
    vis, cam = None, None
    if not a.no_camera:
        from duck_kin import DuckKin
        cam = apc.ShmCamera()
        starts = home_vision.StartViews()
        if os.path.exists(a.views_file) and os.path.getmtime(a.views_file) >= start["t"] - 1.0:
            kin = DuckKin()
            starts = home_vision.StartViews.load(a.views_file, home_vision.TopView(kin, cam.w, cam.h))
        print(f"start views: {len(starts.views)}", flush=True)
        if finder is not None and caller.get("embedding") is not None:
            finder.want_embedding(1000)
        vis = Vision(DuckKin(), odom, starts, cam.latest, fol.at, finder=finder,
                     caller_emb=(caller or {}).get("embedding"))
    ctl = GoHome(odom, start, caller, fol.latest, apc.send_file(a.cmd), read_cmd=lambda: read_json(a.cmd),
                 log=lambda s: print(s, flush=True), max_s=a.max_s + SEEK_S + EYE_CONTACT_S[1], faces=faces_fn,
                 fix=vis.fix if vis is not None and vis.starts.views else None,
                 people=vis.people if vis is not None and finder is not None else None, caller_stop=a.caller_stop)
    try:
        while ctl.phase not in ("done", "failed"):
            if vis is not None:
                fol.poll()
                vis.poll(time.time())
            ctl.step()
            time.sleep(0.05)
        if vis is not None and ctl.result is not None:
            ctl.result.update(pose_source=pose_src, vision_cost=vis.cost(), vo_steps=vis.vo_steps)
    except KeyboardInterrupt:
        apc.send_file(a.cmd)({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0})
        print("interrupted: walk at zero command written")
        return
    finally:
        if finder is not None:
            try:
                finder.stop()
            except Exception:   # noqa: BLE001
                pass
        if cam is not None:
            cam.close()
    print(json.dumps(ctl.result))


if __name__ == "__main__":
    main()
