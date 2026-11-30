"""Ball tracker for the approach: an EKF over the ball's floor position in the robot's foot frame that fuses every
motion source the robot has, each with its measured noise, with the camera's ground-plane sightings.

Standard design (ball-fusion-20261128/DESIGN.md): an egocentric target filter (Rhoban's RoboCup ball filter; EKF target
tracking with gating and out-of-sequence measurements, Bar-Shalom et al.) whose motion model is the legged-robot
odometry fusion (Bloesch et al. 2012, Pronto, contact-aided invariant EKF): IMU rotation, leg-kinematic stance-foot
displacement, accelerometer with zero-velocity updates, here with the walk command's fitted speed as the prior.

State m = [bx, by, u, w]:
  bx, by   the ball's floor position in the foot frame now (x forward, y left, m; approach.py's frame)
  u, w     the robot's forward and sideways ground speed in its own frame (m/s)
Motion sources, each optional, each with its own noise (constants below, sources in DESIGN.md):
  IMU yaw     the ball turns by minus the heading change (always used)
  command     u, w = c + e: c follows the command's fitted mean speed (ball-fusion-20261128/speed_fit.json) with time
              constant SPEED_TAU_S (onset and coast); e is the move's own speed error, its variance set to the fitted
              spread when the command class changes and held for the move (a Gauss-Markov bias with BIAS_TAU_S), so the
              position variance between sightings grows with the distance walked and the camera can learn e
  accel       horizontal linear acceleration (gravity removed with the BNO085 orientation, linear_accel_heading()):
              its 0.4 s spread tells still from stepping, which gives zero-velocity updates when the body is still,
              a stalled command (stepping never started) and a coast (stepping after the command ended); its
              integrated value enters u, w with weight ACC_GAIN, 0 by measured drift (a bias learned during still
              spells is kept for a nonzero gain)
  legs        LegOdometry: the stance (lower) sole held fixed, the trunk's displacement read from the joint angles;
              a velocity reading whose information is capped at one LEG_SD reading per LEG_INFO_S
Camera update: the sighting's floor position, stamped at frame capture, is moved into the current frame through the
stored pose history (the 0.06 s frame lag; a slow learned detector's seconds-old boxes), with range-bearing noise that
grows with range ((h^2 + r^2) / h per rad of ray angle, target_ground.py), walking, rocking and head motion; a
Mahalanobis gate drops a sighting that does not fit (the own foot); two gated sightings that agree re-seed the filter.
Output: estimate(t) -> (x, y, cov); status() says blind and uncertain; sigma_after() predicts the growth of walking
on blind, so approach can stop and look in place of the BLIND_MAX_M / PATH_SLACK budgets.

Pure numpy except LegOdometry (duck_kin, numpy). Angles rad, time s, lengths m.
"""
import collections
import json
import os
import math

import numpy as np

# --- command speed prior (fit_speed.py -> speed_fit.json, 2026-11-28 robot record: forward n 3, back n 7, turn n 2)
# model d = v x command duration; the speed lags the command by SPEED_TAU_S and coasts as long after it
SPEED_FWD = (0.099, 0.049)       # m/s at vx 0.25 (scaled by vx / 0.25): 3.4 cm / 0.37 s, 11.9 / 0.79, 7.5 / 1.4
SPEED_BACK = (-0.0045, 0.015)    # vx < 0 (vx -0.4 on this policy hardly retreats: 1 of 7 step backs moved)
SPEED_TURN = (0.0275, 0.015)     # vx 0, vtheta != 0: "turning in place" walks forward (5.7 cm / 2.66 s, ~10 / 2.98)
# Per walking policy: the speeds above are S3's (bw-s3-wh-2). Another walker on the robot puts its own in
# ~/duck-speed-prior.json {"policy": ..., "fwd": [m, sd], "back": [m, sd], "turn": [m, sd], "source": ...}; the file is
# read once at import. 2026-11-30: the TB2 walkers back about 20 times faster than S3 (leg odometry of their robot
# logs scaled by S3's forward truth), and with S3's -0.0045 the gated camera was refused while the robot backed far.
_sp = {}
try:
    with open(os.path.expanduser("~/duck-speed-prior.json")) as _f:
        _sp = json.load(_f)
    SPEED_FWD = tuple(_sp.get("fwd", SPEED_FWD))
    SPEED_BACK = tuple(_sp.get("back", SPEED_BACK))
    SPEED_TURN = tuple(_sp.get("turn", SPEED_TURN))
    SPEED_PRIOR_SOURCE = _sp.get("policy", "file")
except (OSError, ValueError):
    SPEED_PRIOR_SOURCE = "S3 constants"
SIDE_SD_STEP = 0.015             # sideways speed sd during a move
STAND_SD = 0.003
COAST_SD = 0.04                  # stepping seen by the accelerometer after the command ended
FREE_SD = (0.10, 0.03)           # no command source: forward and sideways speed sd, mean 0
SPEED_TAU_S = 0.4                # the commanded response's lag: median first foot lift 0.40 s (n 16, 0.36-0.58)
BIAS_TAU_S = 3.0                 # the move's speed error is held about this long (a move lasts 0.3-4 s)

# --- IMU heading (FINDINGS 2026-11-28: 1 s sd 0.002 deg standing, camera agreement within 1.5 deg over moves)
YAW_RATE_SD_STAND = 0.002        # rad/s
YAW_RATE_SD_STEP = 0.03          # rad/s while stepping
YAW_SCALE_SD = 0.03              # fraction of the heading change
IMU_DELAY_S = 0.025              # imu_added_delay_ms 0: the pipeline (~15 ms) plus half a 50 Hz period

# --- accelerometer (BNO085 raw accel rotated by its quaternion; replay data/ticks.npz: 0.4 s spread of the horizontal
# linear acceleration is 0.02-0.03 m/s^2 standing (median, n 15446 ticks more than 2 s after a move), 1.9 m/s^2 median
# while stepping; 25 % of command ticks read under 0.37, the stalls)
ACC_WIN_S = 0.4
ACC_STILL = 0.1                  # spread under this (and |gyro| under ZUPT_GYRO): still
ACC_STEP = 0.6                   # spread over this: stepping
ZUPT_GYRO = 0.3                  # rad/s
ZUPT_SD = 0.005                  # m/s, still body; information capped at one reading per ZUPT_INFO_S
ZUPT_INFO_S = 0.2
STALL_S = 0.8                    # a moving command with a still body this long: the speed prior drops to standing
#                                  (the first foot lift comes 0.36-0.58 s after the command)
ACC_GAIN = 0.0                   # weight of the high-passed integrated acceleration in u, w. Measured noise sets it to 0:
#                                  18 rest-to-rest moves on the record end with an integrated forward velocity of
#                                  0.014-0.60 m/s (median 0.13; it should be 0), more than the speed itself, against
#                                  the command's 0.08 and the legs' 0.025 m/s; with gain 1 and a 0.1-0.5 s leak the
#                                  five truth moves' mean error rose from 2.3 to 4.0-8.4 cm (DESIGN.md). The
#                                  accelerometer still enters through still / stepping: zero-velocity updates, stall, coast
ACC_LEAK_S = 0.25                # the integrated acceleration's time constant when ACC_GAIN > 0
ACC_SD = 0.5                     # m/s^2 white noise on the integrated acceleration (sway)
ACC_BIAS_SD = 0.1                # m/s^2 bias left after the still-spell estimate (the move means above)
ACC_BIAS_ALPHA = 0.02            # bias EMA per still tick

# --- leg odometry (the five camera-truth moves: errors 1.4-3.3 cm per move whatever its length, FINDINGS section 2)
LEG_SD = 0.015                   # m/s: the legs lead (2026-11-30 replay of e2e_1130c/d/e/i: estimate errors 30.2/26.1/6.0/5.0 cm
#                                  -> 1.6/1.5/2.6/2.1 cm with 0.015/0.03/0.2 s; the prior then barely matters). Was 0.025
LEG_SD_BACK = 0.03               # m/s (was 0.05; check the first back move at power-on: g back 1 legs read 6.6 cm over the camera) under a backward command: the legs read 0.0 for a 3.4 cm step back (truth move
#                                  k 2) and +2 to +3 cm forward where the camera saw the body 3-4 cm further from the
#                                  ball (e2ec a1 84.4 s, a2 13.7 s replay windows): the stance sole slides backward
LEG_BACK_COAST_S = 1.5           # the slide sd holds this long after the last backward command: in e2ec a1 176.0-177.0 s
#                                  the coast after a -0.4 step back read +3 cm/s forward
LEG_INFO_S = 0.2                 # s (was 1.0): 2026-11-30 replay above
LEG_MAX_V = 0.3                  # m/s: a per-tick leg reading above this is a stance-switch jump, dropped (replay ticks:
#                                  walking median 0.005, p99 0.26, p99.9 0.46 m/s, 0.5 % above 0.3; body speed <= 0.15)
# Per walking policy (~/duck-speed-prior.json "leg_max_v"): 0.3 was S3's. TB2 a1 walks at 0.26 m/s under vx 0.25 and its
# real gait ticks reach 0.72 m/s (standing ticks never above 0.3): robot 2026-11-30 12:43 e2e_1130c, the 0.3 cut dropped
# 60 of 171 walking ticks, the legs read 11.7 cm, the robot walked about 63 cm and overshot the ball 20 cm; uncut 61.2 cm.
LEG_MAX_V = float(_sp.get("leg_max_v", LEG_MAX_V))

# --- camera (u20cam_mount.json fit: rms 8 mm near, 15.8 mm held out at 0.7 m; FINDINGS: walking readings ~1.5 cm off)
CAM_H = 0.20
SIGMA0 = 0.005
SIGMA_ANG = math.radians(0.5)
SIGMA_BEARING = math.radians(1.0)
SIGMA_WALK = 0.015
HEAD_LAG_S = 0.03
ROCK_GYRO = 1.0
SIGMA_ROCK = 0.01
SIGMA_CUT_R = 0.05

GATE_D2 = 9.21                   # chi-square, 2 dof, 99 %
REJECT_AGREE_M = 0.05
REJECT_AGREE_S = 1.5
TRACK_LOST_S = 3.0               # no accepted sighting this long: a gated sighting starts a new track at once
# The ball itself moves: the 15 mm ball rolls when a foot touches it. On the 2026-11-28 record it rolled once, when a
# forward burst stepped onto it at x 0.055 (re-found 30 cm away); step backs, turns and face turns with the ball at
# x 0.045-0.084 left it in place (truth moves k 2, 5, 34). So: a slow random walk for the unseen, and a growth only while
# the robot walks forward (or coasts) with the ball in front of its toes (toes at x 0.02-0.03 standing).
BALL_WALK_SD = 0.003             # m per sqrt(s)
KICK_SD_RATE = 0.43              # m/s of sd growth in each axis while the body moves toward a ball at the toes: the
#                                  kick of e2ec a1 95.8-96.1 s rolled the ball 13 cm forward-right in 0.3 s (0.43 m/s)
KICK_U = 0.02                    # m/s forward body speed (state) that counts as moving toward the ball
KICK_X, KICK_Y = 0.07, 0.05
BALL_SD_MAX = 0.5
HISTORY_S = 8.0

BLIND_SIGMA_M = 0.03
BLIND_AGE_S = 1.0

ALL_SOURCES = ("cmd", "acc", "legs")


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def quat_mat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def linear_accel_heading(acc_raw, quat_raw, body_yaw, g=9.795):
    """Horizontal linear acceleration (forward, left; m/s^2) in the body's heading frame from the BNO085's raw
    accelerometer (sensor frame, gravity included) and raw quaternion (w, x, y, z): rotate to the world, take gravity
    off (g: the standing median on the 2026-11-28 record), turn by minus the body yaw (walk_brain.yaw_of(body_quat))."""
    f = quat_mat(quat_raw) @ np.asarray(acc_raw, float)
    return rot(-body_yaw) @ f[:2]


def speed_prior(cmd):
    """(mean u, sd u, sd w) for a brain command dict (mode, vx, vtheta); None or a non-walk mode -> standing."""
    if not cmd or cmd.get("mode", "walk") != "walk":
        return 0.0, STAND_SD, STAND_SD
    vx, vth = float(cmd.get("vx") or 0.0), float(cmd.get("vtheta") or 0.0)
    if vx > 1e-6:
        return SPEED_FWD[0] * vx / 0.25, SPEED_FWD[1] * vx / 0.25, SIDE_SD_STEP
    if vx < -1e-6:
        return SPEED_BACK[0], SPEED_BACK[1], SIDE_SD_STEP
    if abs(vth) > 1e-6:
        return SPEED_TURN[0], SPEED_TURN[1], SIDE_SD_STEP
    return 0.0, STAND_SD, STAND_SD


def measurement_cov(xy, quality=None):
    """2x2 covariance of a floor sighting at xy (foot frame) from its range-bearing error model."""
    q = quality or {}
    x, y = float(xy[0]), float(xy[1])
    r = max(math.hypot(x, y), 1e-3)
    h = float(q.get("cam_h") or CAM_H)
    dr_dang = (h * h + r * r) / h
    extra = 0.0
    if q.get("walking"):
        extra += SIGMA_WALK
    if q.get("gyro") is not None and float(q["gyro"]) > ROCK_GYRO:
        extra += SIGMA_ROCK
    hr = abs(float(q.get("head_rate") or 0.0))
    sr = math.hypot(SIGMA0 + SIGMA_ANG * dr_dang + hr * HEAD_LAG_S * dr_dang, extra)
    st = math.hypot(SIGMA0 + r * SIGMA_BEARING, extra)
    if q.get("cut"):
        sr = max(sr, SIGMA_CUT_R)
    U = rot(math.atan2(y, x))
    return U @ np.diag([sr * sr, st * st]) @ U.T


class LegOdometry:
    """Trunk displacement from the joint reads with the lower sole as the stance foot held fixed (the move-scatter
    odom.py rule, hysteresis HYST). step(q, gb, yaw) -> (dx, dy) in the body frame of the previous call, or None on the
    first call. q: dict by joint name or a list in walk_brain.NAMES order (then pass names)."""
    HYST = 0.003

    def __init__(self, kin=None, names=None):
        if kin is None:
            from duck_kin import DuckKin
            kin = DuckKin()
        self.kin, self.names = kin, names
        self.stance = self.anchor = None
        self.pos = np.zeros(2)
        self.last = None

    def feet(self, q, gb):
        qd = q if isinstance(q, dict) else {n: q[i] for i, n in enumerate(self.names)}
        Rs, ps = self.kin.place(qd, gb)
        out = []
        for g in self.kin.feet:
            w = (g["v"] @ g["R"].T + g["p"]) @ Rs[g["body"]].T + ps[g["body"]]
            out.append((w.mean(0)[:2], float(w[:, 2].min())))
        return out

    def step(self, q, gb, yaw):
        f = self.feet(q, gb)
        H = rot(yaw)
        if self.stance is None:
            self.stance = 0 if f[0][1] <= f[1][1] else 1
            self.anchor = H @ f[self.stance][0]
        else:
            o = 1 - self.stance
            if f[o][1] < f[self.stance][1] - self.HYST:
                self.stance = o
                self.anchor = self.pos + H @ f[o][0]
        self.pos = self.anchor - H @ f[self.stance][0]
        prev, self.last = self.last, (self.pos.copy(), yaw)
        if prev is None:
            return None
        return rot(-prev[1]) @ (self.pos - prev[0])


class BallFusion:
    """predict(t, imu_yaw, gyro, cmd[, acc_h, odo_dxy]) every control tick; update(t_frame, ball_xy_foot, quality) per
    sighting stamped at frame capture; estimate(t) -> (x, y, cov); reset(xy, cov); status(t); sigma_after(s, cmd).
    sources: which motion sources to use besides the IMU heading (ablation): any of "cmd", "acc", "legs"."""

    def __init__(self, imu_delay_s=IMU_DELAY_S, gate_d2=GATE_D2, sources=ALL_SOURCES, static=False):
        """static=True: the target cannot move (a start spot, a standing person): no drift (BALL_WALK_SD) and no
        kick inflation; only the robot's own motion grows its covariance."""
        self.static = static
        self.imu_delay = imu_delay_s
        self.gate = gate_d2
        self.sources = set(sources)
        self.m = None
        self.P = None
        self.u_prior = (0.0, STAND_SD, STAND_SD)
        self.t = None
        self.yaw = None
        self.pose = np.zeros(3)
        self.path_sd = 0.0
        self.hist = collections.deque()
        self.last_update_t = None
        self.rejected = collections.deque(maxlen=4)
        self.n_acc = self.n_rej = self.n_reseed = self.n_zupt = 0
        self.accs = collections.deque()          # (t, ax, ay) for the still / stepping test
        self.acc_bias = np.zeros(2)
        self.v_acc = np.zeros(2)                 # leaky integral of the bias-removed acceleration
        self.c = np.zeros(2)                     # the command response's mean speed (u, w)
        self.prior_key = None
        self.motion = None                       # "still", "stepping", None (between or no accelerometer)
        self.still_since = None
        self.cmd_moving_since = None
        self.cmd_change_t = None                 # when the command last started or stopped moving the robot
        self.back_t = None                       # last tick with a backward command

    # --- motion -------------------------------------------------------------------------------------------------
    def _motion(self, t, acc_h, gyro):
        self.accs.append((t, float(acc_h[0]), float(acc_h[1])))
        while self.accs and self.accs[0][0] < t - ACC_WIN_S:
            self.accs.popleft()
        if len(self.accs) < 5:
            return None
        a = np.array([(x, y) for _, x, y in self.accs])
        spread = float(np.linalg.norm(a.std(0)))
        g = 0.0 if gyro is None else float(gyro)
        if spread < ACC_STILL and g < ZUPT_GYRO:
            return "still"
        if spread > ACC_STEP:
            return "stepping"
        return None

    def _prior(self, t, cmd):
        moving_cmd = speed_prior(cmd)[1] > STAND_SD
        if moving_cmd and self.cmd_moving_since is None:
            self.cmd_moving_since = self.cmd_change_t = t
        if not moving_cmd:
            if self.cmd_moving_since is not None:
                self.cmd_change_t = t
            self.cmd_moving_since = None
        if (cmd or {}).get("vx", 0) < 0:
            self.back_t = t
        if "cmd" in self.sources:
            p = speed_prior(cmd)
        else:
            p = (0.0, FREE_SD[0], FREE_SD[1])
        if "acc" in self.sources and self.motion is not None:
            if self.motion == "still" and self.still_since is not None and (
                    (moving_cmd and t - max(self.still_since, self.cmd_moving_since) > STALL_S) or not moving_cmd):
                return (0.0, STAND_SD, STAND_SD)        # still body: stopped, or a command that never stepped
            if self.motion == "stepping" and not moving_cmd and "cmd" in self.sources:
                return (0.0, COAST_SD, SIDE_SD_STEP)    # coasting after the command ended
        return p

    def predict(self, t, imu_yaw, gyro=None, cmd=None, acc_h=None, odo_dxy=None):
        """Carry the state to control time t. imu_yaw: body heading (rad, + left); gyro: |trunk gyro| (rad/s) or the
        vector; cmd: the walk command in force; acc_h: horizontal linear acceleration in the heading frame
        (linear_accel_heading); odo_dxy: LegOdometry's body displacement since the last tick."""
        t = float(t)
        if gyro is not None and not np.isscalar(gyro):
            gyro = float(np.linalg.norm(gyro))
        if acc_h is not None and "acc" in self.sources:
            mo = self._motion(t, acc_h, gyro)
            if mo == "still" and self.motion != "still":
                self.still_since = t
            self.motion = mo
        if self.t is None:
            self.t, self.yaw = t, float(imu_yaw)
            self.pose[2] = float(imu_yaw)
            self._push()
            self.u_prior = self._prior(t, cmd)
            return
        dt = t - self.t
        if dt <= 0:
            return
        dpsi = wrap(float(imu_yaw) - self.yaw)
        self.yaw = float(imu_yaw)
        self.u_prior = mu, su, sw = self._prior(t, cmd)
        new_move = self.prior_key != (mu, su, sw)
        self.prior_key = (mu, su, sw)
        stepping = su > STAND_SD
        a = math.exp(-dt / SPEED_TAU_S)
        bb = math.exp(-dt / (BIAS_TAU_S if su > STAND_SD else SPEED_TAU_S))   # standing: the move's error dies with the gait
        c_new = a * self.c + (1 - a) * np.array([mu, 0.0])
        use_acc = acc_h is not None and "acc" in self.sources
        if use_acc and self.motion == "still":
            self.acc_bias += ACC_BIAS_ALPHA * (np.asarray(acc_h, float) - self.acc_bias)
        if self.m is not None:
            bx, by, u, w = self.m
            d = np.array([u * dt, w * dt])
            R = rot(-dpsi)
            pb = np.array([bx, by]) - d
            b_new = R @ pb
            F = np.eye(4)
            F[:2, :2] = R
            F[:2, 2] = -R @ np.array([dt, 0.0])
            F[:2, 3] = -R @ np.array([0.0, dt])
            F[2, 2] = F[3, 3] = bb
            dR = np.array([[-math.sin(dpsi), math.cos(dpsi)], [-math.cos(dpsi), -math.sin(dpsi)]])
            G = dR @ pb
            yaw_sd = (YAW_RATE_SD_STEP if stepping else YAW_RATE_SD_STAND) * dt + YAW_SCALE_SD * abs(dpsi)
            Q = np.zeros((4, 4))
            Q[:2, :2] = np.outer(G, G) * yaw_sd ** 2 + np.eye(2) * (0.0 if self.static else BALL_WALK_SD ** 2 * dt)
            toward = (cmd or {}).get("vx", 0) > 0 or su == COAST_SD or u > KICK_U
            if not self.static and toward and self.motion != "still" and -0.02 < bx < KICK_X and abs(by) < KICK_Y \
                    and self.P[0, 0] < BALL_SD_MAX ** 2:
                Q[:2, :2] += np.eye(2) * (KICK_SD_RATE * dt) ** 2 * (2 * math.sqrt(self.P[0, 0]) / (KICK_SD_RATE * dt) + 1)
            Q[2, 2] = (1 - bb * bb) * su * su
            Q[3, 3] = (1 - bb * bb) * sw * sw
            e = np.array([u, w]) - self.c
            if use_acc and ACC_GAIN:
                lk = math.exp(-dt / ACC_LEAK_S)
                walking_now = self.motion == "stepping" and stepping   # planted feet: no translation to integrate
                v_new = lk * self.v_acc + ((np.asarray(acc_h, float) - self.acc_bias) * dt if walking_now else 0.0)
                e = e + ACC_GAIN * (v_new - self.v_acc)
                self.v_acc = v_new
                q_acc = (ACC_SD * dt) ** 2 + (ACC_BIAS_SD * dt) ** 2 + 2 * (ACC_BIAS_SD * ACC_LEAK_S) ** 2 * dt / ACC_LEAK_S
                Q[2, 2] += ACC_GAIN ** 2 * q_acc
                Q[3, 3] += ACC_GAIN ** 2 * q_acc
            un, wn = c_new + bb * e
            self.m = np.array([b_new[0], b_new[1], un, wn])
            self.P = F @ self.P @ F.T + Q
            if new_move:   # a new move: its own speed error, as wide as the fitted spread
                for i, sd in ((2, su), (3, sw)):
                    if self.P[i, i] < sd * sd:
                        self.P[i, i] = sd * sd
            Hv = np.zeros((2, 4))
            Hv[0, 2] = Hv[1, 3] = 1.0
            settled = self.cmd_change_t is None or t - self.cmd_change_t > ACC_WIN_S   # window holds this command only
            if use_acc and self.motion == "still" and settled:
                self.n_zupt += 1
                self._kalman(-self.m[2:], Hv, np.eye(2) * ZUPT_SD ** 2 * (ZUPT_INFO_S / dt))
            if odo_dxy is not None and "legs" in self.sources:
                z = np.asarray(odo_dxy, float) / dt
                if float(np.linalg.norm(z)) > LEG_MAX_V:
                    z = None
            if odo_dxy is not None and "legs" in self.sources and z is not None:
                sliding = self.back_t is not None and t - self.back_t < LEG_BACK_COAST_S
                sd = LEG_SD_BACK if sliding else LEG_SD
                self._kalman(z - self.m[2:], Hv, np.eye(2) * sd ** 2 * (LEG_INFO_S / dt))
            u_mean, u_sd, w_mean = self.m[2], math.sqrt(self.P[2, 2]), self.m[3]
        else:
            u_mean, u_sd, w_mean = c_new[0], su, 0.0
        self.c = c_new
        X, Y, Psi = self.pose
        Psi += dpsi
        c, s = math.cos(Psi), math.sin(Psi)
        self.pose = np.array([X + (u_mean * c - w_mean * s) * dt, Y + (u_mean * s + w_mean * c) * dt, Psi])
        self.path_sd += u_sd * dt
        self.t = t
        self._push()

    def _push(self):
        self.hist.append((self.t - self.imu_delay, self.pose[0], self.pose[1], self.pose[2], self.path_sd))
        while self.hist and self.hist[0][0] < self.t - HISTORY_S:
            self.hist.popleft()

    def _pose_at(self, t):
        h = self.hist
        if not h or t < h[0][0] - 0.05:
            return None
        if t >= h[-1][0]:
            return np.array(h[-1][1:])
        lo, hi = 0, len(h) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if h[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        a, b = h[lo], h[hi]
        f = 0.0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
        return np.array(a[1:]) + f * (np.array(b[1:]) - np.array(a[1:]))

    def to_now(self, t_frame, xy):
        """A floor point seen in the body frame at capture time t_frame, in the body frame now, and the body's
        translation sd between the two; (None, None) when t_frame is older than the history."""
        p0 = self._pose_at(float(t_frame))
        if p0 is None:
            return None, None
        p1 = np.array([self.pose[0], self.pose[1], self.pose[2], self.path_sd])
        world = p0[:2] + rot(p0[2]) @ np.asarray(xy, float)
        return rot(-p1[2]) @ (world - p1[:2]), max(0.0, p1[3] - p0[3])

    # --- camera -------------------------------------------------------------------------------------------------
    def update(self, t_frame, ball_xy_foot, quality=None):
        """One sighting: floor position (foot frame) projected with the joints read at capture time t_frame.
        quality: cut, walking, gyro (|rad/s|), head_rate (rad/s), cam_h (m). Returns dict accepted, d2, why."""
        q = quality or {}
        z, lag_sd = self.to_now(t_frame, ball_xy_foot)
        if z is None:
            return dict(accepted=False, d2=None, why="older than the pose history")
        Rm = measurement_cov(ball_xy_foot, q) + np.eye(2) * lag_sd ** 2
        if self.m is None:
            self._seed(z, Rm)
            self.last_update_t = float(t_frame)
            self.n_acc += 1
            return dict(accepted=True, d2=0.0, why="first sighting")
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        y = z - self.m[:2]
        S = H @ self.P @ H.T + Rm
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > self.gate and self.last_update_t is not None and t_frame - self.last_update_t > TRACK_LOST_S:
            self._seed(z, Rm, keep_speed=True)
            self.rejected.clear()
            self.last_update_t = float(t_frame)
            self.n_reseed += 1
            return dict(accepted=True, d2=d2, why="new track: no accepted sighting for TRACK_LOST_S")
        if d2 > self.gate:
            self.n_rej += 1
            for tr, zr in self.rejected:
                zr_now, _ = self.to_now(tr, zr)
                if zr_now is not None and t_frame - tr < REJECT_AGREE_S and np.hypot(*(zr_now - z)) < REJECT_AGREE_M:
                    self._seed(z, Rm, keep_speed=True)
                    self.rejected.clear()
                    self.last_update_t = float(t_frame)
                    self.n_reseed += 1
                    return dict(accepted=True, d2=d2, why="re-seeded: two gated sightings agree (ball moved)")
            self.rejected.append((float(t_frame), np.asarray(ball_xy_foot, float)))
            return dict(accepted=False, d2=d2, why="gated (Mahalanobis)")
        self._kalman(y, H, Rm)
        self.rejected.clear()
        self.last_update_t = max(self.last_update_t or -1e18, float(t_frame))
        self.n_acc += 1
        return dict(accepted=True, d2=d2, why="")

    def _kalman(self, y, H, R):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.m = self.m + K @ y
        IKH = np.eye(4) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def _seed(self, xy, cov, keep_speed=False):
        mu, su, sw = self.u_prior
        u, w = (self.m[2], self.m[3]) if keep_speed and self.m is not None else (self.c[0], self.c[1])
        Puu = self.P[2:, 2:].copy() if keep_speed and self.P is not None else np.diag([su * su, sw * sw])
        self.m = np.array([xy[0], xy[1], u, w], float)
        self.P = np.zeros((4, 4))
        self.P[:2, :2] = cov
        self.P[2:, 2:] = Puu

    def clear(self):
        """Drop the track (no estimate until the next sighting or reset); the robot's own state, pose history and
        accelerometer window are kept."""
        self.m = self.P = self.last_update_t = None
        self.rejected.clear()

    def reset(self, xy, cov):
        """Put the ball at xy (foot frame, now) with covariance cov (2x2, or a scalar sd in m)."""
        c = np.eye(2) * float(cov) ** 2 if np.isscalar(cov) else np.asarray(cov, float)
        self._seed(np.asarray(xy, float), c, keep_speed=self.m is not None)
        self.rejected.clear()

    # --- output -------------------------------------------------------------------------------------------------
    def _propagate(self, t, prior=None, walk_s=None):
        if self.m is None:
            return None, None
        mu, su, sw = prior or self.u_prior
        c = self.c.copy()
        dt_total = walk_s if walk_s is not None else (max(0.0, float(t) - self.t) if t is not None else 0.0)
        m, P = self.m.copy(), self.P.copy()
        if dt_total <= 0:
            return m, P
        n = max(1, int(math.ceil(dt_total / 0.02)))
        dt = dt_total / n
        a = math.exp(-dt / SPEED_TAU_S)
        bb = math.exp(-dt / (BIAS_TAU_S if su > STAND_SD else SPEED_TAU_S))   # standing: the move's error dies with the gait
        F = np.eye(4)
        F[0, 2] = F[1, 3] = -dt
        F[2, 2] = F[3, 3] = bb
        Q = np.diag([0.0, 0.0, (1 - bb * bb) * su * su, (1 - bb * bb) * sw * sw])
        if prior is not None and prior != tuple(self.u_prior):   # a new move under another command
            P[2, 2], P[3, 3] = max(P[2, 2], su * su), max(P[3, 3], sw * sw)
        for _ in range(n):
            c_new = a * c + (1 - a) * np.array([mu, 0.0])
            e = m[2:] - c
            m = np.array([m[0] - m[2] * dt, m[1] - m[3] * dt, *(c_new + bb * e)])
            c = c_new
            P = F @ P @ F.T + Q
        return m, P

    def estimate(self, t=None):
        """(x, y, cov 2x2) of the ball in the foot frame at time t (default: the last predict); None before a sighting."""
        m, P = self._propagate(t)
        return None if m is None else (float(m[0]), float(m[1]), P[:2, :2].copy())

    def observe_ground_displacement(self, start_t, end_t, world_delta, sd):
        """Reconcile motion already elapsed with a trusted floor registration."""
        if end_t <= start_t:
            return False
        start, end = self._pose_at(start_t), self._pose_at(end_t)
        if start is None or end is None:
            return False
        residual = np.asarray(world_delta, float) - (end[:2] - start[:2])
        self.pose[:2] += residual
        duration = end_t - start_t
        if self.m is not None:
            last_seen = start_t if self.last_update_t is None else max(start_t, self.last_update_t)
            fraction = max(0.0, (end_t - last_seen) / duration)
            self.m[:2] -= rot(-self.yaw) @ residual * fraction
            self.P[:2, :2] += np.eye(2) * (sd * fraction) ** 2
        for i, (t, x, y, yaw, path_sd) in enumerate(self.hist):
            if t > start_t:
                fraction = min(1.0, (t - start_t) / duration)
                self.hist[i] = (t, x + fraction * residual[0], y + fraction * residual[1], yaw, path_sd)
        return True

    def observe_ground_velocity(self, velocity, sd):
        """Use a measured floor-relative velocity in the current body frame."""
        if self.m is None:
            return False
        H = np.zeros((2, 4))
        H[0, 2] = H[1, 3] = 1.0
        self._kalman(np.asarray(velocity, float) - self.m[2:], H, np.eye(2) * sd ** 2)
        return True

    def speed(self):
        """(u, w, cov 2x2): the robot's forward and sideways ground speed as the filter sees it."""
        return None if self.m is None else (float(self.m[2]), float(self.m[3]), self.P[2:, 2:].copy())

    def sigma(self, t=None):
        e = self.estimate(t)
        return None if e is None else math.sqrt(max(np.linalg.eigvalsh(e[2])))

    def sigma_after(self, walk_s, cmd):
        """Position sd (m, largest axis) if the robot walks walk_s more seconds under cmd without a sighting."""
        m, P = self._propagate(None, prior=speed_prior(cmd), walk_s=walk_s)
        return None if m is None else math.sqrt(max(np.linalg.eigvalsh(P[:2, :2])))

    def status(self, t=None, sigma_max=BLIND_SIGMA_M, age_max=BLIND_AGE_S):
        """dict: sigma (m), age (s since the newest accepted sighting's capture), blind, uncertain, stop_and_look
        (blind and uncertain), motion (accelerometer: still / stepping / None)."""
        tt = self.t if t is None else float(t)
        sg = self.sigma(t)
        age = None if self.last_update_t is None or tt is None else tt - self.last_update_t
        blind = age is None or age > age_max
        unc = sg is None or sg > sigma_max
        return dict(sigma=sg, age=age, blind=blind, uncertain=unc, stop_and_look=blind and unc, motion=self.motion)
