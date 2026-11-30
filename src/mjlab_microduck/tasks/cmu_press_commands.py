"""Presses from a quiet stand, delivered the way the robot's brain delivers them, and the phone's head pose.

Why (battery walk S2, robot 2026-11-23/24): bw-s2c-b1/b2 walk, but a press from a quiet stand often does not start (b1
right turn in place at 0.5 rad/s started 3 of 15 times; with the head raised by the phone 6 of 7 presses did not
start). In training the twist changes at random times while the robot already moves and reaches the policy as a raw
step; on the robot a press follows a quiet stand and reaches the policy through walk_wired.py's command EMA and
walk_brain.py's turn law. Head commands in training are four independent uniform draws; the phone moves one head joint
far from default and leaves the others at default (walk_brain.py Brain.head_target: an omitted joint gets 0).

Three switches, each alone, all off by default (all off: apply_press_options changes nothing, the cfg stays the same
object with the same terms):

--settled-start-share S   in this share of envs (drawn per env at each episode reset) the twist is exactly zero until
    the robot has been quiet for a dwell drawn uniform in DWELL_S (1 to 4 s); then one press: forward PRESS_VX, back
    (one of PRESS_BACK_VX), turn left or right in place (one of PRESS_WZ), the four kinds in equal shares, held uniform
    HOLD_S (2 to 6 s), then released to exactly zero; the cycle repeats. Quiet = base linear speed in the plane below
    QUIET_LIN and base angular speed (3D norm) below QUIET_ANG, and the twist the policy sees exactly zero, all
    continuously (the timer restarts at any violation). A robot that never gets quiet is still pressed: once the
    twist has been exactly zero for a time drawn per cycle in --settled-start-max-wait (default MAX_WAIT_S 4 to 8 s),
    the press starts, quiet or not. Window statistics STAT_NAMES (presses per settled episode, share of starts by the
    time limit, mean wait) are in tick_stats(). Other envs keep today's sampling.
--press-path raw|deployed   raw: the press reaches the policy as a step. deployed (settled envs only): every control
    tick heading_hold.BrainTurnLaw (walk_wired.py EMA 0.2, then walk_brain.py's held heading, its PI on walks, its
    feedback and 1.25 clamp in place, trained_command clips), and after release the EMA decay to zero; the heading
    the law reads is the true heading 0 to 2 ticks old (age drawn per press), the trim uniform in [-T, T] per press
    with T = --heading-hold-trim (0 when that option is 0). The twist the policy sees IS the command term's output,
    and every tracking reward reads the same term (command_manager.get_command("twist")), so tracking is measured
    against the delivered (smoothed, fed-back) twist, the view the actor has. Settled envs are taken out of
    heading_hold.py's forward zero-turn bucket (its _hold_excluded), so the two laws never act on one env.
--phone-head-share H   in this share of the settled envs (drawn at episode reset) the head command is the phone's:
    one joint (head_pitch or head_yaw, equal shares) far from default, the other three exactly 0. Pitch: an absolute
    angle in PHONE_PITCH_ABS (-0.75, 0.9) rad, as a delta from the 0.3491 default clipped at 1.10 (walk_brain.py
    HEAD_RANGE); yaw: a delta in +-PHONE_YAW_MAX 0.6. "Far" = |delta| >= PHONE_MIN_DELTA 0.25 rad. Set at the episode
    start and, after each release, HEAD_REDRAW_AFTER_RELEASE_S 1 s later (held through the press and the release); a
    press never starts less than HEAD_LEAD_S 1 s after the head was set. deployed: the head delta follows walk_brain.py's
    HEAD_ALPHA 0.2 EMA from the previous delta; raw: a step.

--near-press-share Q   (needs --settled-start-share > 0 and --press-path deployed; default 0 = off) the near-ball
    bucket. Why (robot 2026-11-28, bw-s3-wh-2 near a ball): -0.4 m/s for 1.2 s does not retreat, an in-place turn at
    0.3 rad/s walks 6 to 10 cm forward, short forward bursts move 3 to 12 cm unpredictably, and the robot keeps moving
    after a command ends; training never commanded |vx| < 0.2, |wz| < 0.5 in place or any sideways press. In a share Q
    of the settled envs (drawn per env at each episode reset, after the settled draw) every press comes from NEAR_KINDS
    in equal shares, one nonzero twist component each: forward vx U NEAR_VX (0.04, 0.12) m/s, left
    vy U NEAR_VY (0.04, 0.10), right -U NEAR_VY, turn left wz U NEAR_WZ (0.15, 0.50) rad/s in place, turn right
    -U NEAR_WZ; held uniform NEAR_HOLD_S (0.4 to 1.6 s, so a forward target is 1.6 to 19 cm, mean 8 cm: the near-ball
    coordinator's moves are 12 cm at most); dwell NEAR_DWELL_S (0.5 to 2.0 s) of quiet, same quiet rule
    and max-wait rule. No backward kind: on the robot bw-s3-wh-2 retreats 0 to 3.4 cm in 1.2 s at -0.4 m/s while this
    simulator retreats 14.4 cm (battery-walk stage N0, 2026-11-28), so a backward step cannot be judged here until the
    robot shows where that gap comes from; the parent's own back presses (-0.2, -0.4) stay in the other envs.
    Delivery: the deployed BrainTurnLaw, unchanged. walk_brain.py Brain.step treats vy != 0 with
    vx = 0 as a walk (moving = hypot(vx, vy) > 1e-3: held heading, PI with trim and integral, clamp TURN_MAX 1.0) and a
    turn with vx = vy = 0 as in place (base = vtheta, held heading leading by at most ARC_LEAD, clamp spin_max, no trim
    or integral); BrainTurnLaw.law has the same branches (heading_hold.py, moving / base / lim). Not reproduced: the
    spin boost file's spin_vx (a forward speed added while turning in place; 0 without the file), as for the presses
    above.
    Head: at each head (re)draw of a near env (episode start; after a release, HEAD_REDRAW_AFTER_RELEASE_S later if
    still waiting) the head command is the robot's look-down pose (approach.py NEAR_HEAD and seepick.py's looks) with
    probability NEAR_LOOK_P 0.7: neck_pitch absolute NEAR_NECK_ABS -0.75 and head_pitch absolute U NEAR_HEAD_PITCH_ABS
    (0.5, 1.45), yaw and roll 0, as deltas from the 0.3491 defaults clipped at HEAD_RANGE (walk_brain.py
    Brain.head_target); else today's draw (the stock uniform head, or the phone head for a phone-head env). Deployed:
    HEAD_ALPHA EMA, started from the head command the env had when the look-down replaces the stock draw. The
    HEAD_LEAD_S rule stays for phone-head envs only (a near press may start while the head still moves, as seepick
    steps while it looks).
    Reward near_pose (near envs only, 0 elsewhere; weight --near-pose-weight W, default 1.0, times the value per s,
    the convention of track_linear_velocity): a target pose (x, y world, yaw) set to the base position (root link) and
    true heading at episode reset and at every press start; each control tick it integrates the delivered twist the
    policy sees: yaw_t += wz dt; (x_t, y_t) += Rz(yaw_t) (vx, vy) dt. After release the delivered twist decays to
    zero, so the target stops and the robot is paid for stopping there and staying. value = NEAR_POS_W 2.0
    exp(-|p_xy - p_t|^2 / s_p^2) + NEAR_YAW_W 1.0 exp(-wrap(yaw - yaw_t)^2 / s_y^2), (s_p, s_y) = --near-pose-sigma
    (default 0.03 m, 0.10 rad). Stock rewards are unchanged, so tracking still pays 4.0 per s at most beside 3.0 here.
    Window statistics NEAR_STAT_NAMES (near_presses_per_episode, near_pos_err_m and near_yaw_err_rad: the pose error
    1.0 s after each release, or at the next press start if sooner) since the last reset_near_stats() (the worker calls
    it after each metrics row); per tick near_share and near_pose_reward_per_s (weighted, mean over near envs).

Quiet thresholds (robot, s2-routine slices 2026-11-23/24, all 8 runs, gyro_body 3D norm): quiet zero-command stance
before a press p50 0.000, p95 0.006, p99 0.008, max 0.019 rad/s (9128 ticks); during a press p50 0.38 rad/s (3848). The
robot has no base-velocity reading; QUIET_ANG 0.10 rad/s is 5 x the quiet maximum and a quarter of the press median.
QUIET_LIN 0.05 m/s is a fifth of the 0.25 m/s forward press (sim-only quantity, not checked against robot data).

What the deployed path does not reproduce: the brain's learned yaw trim (a constant per press here, drawn), the spin
boost file and per-press spin_max keys (the default clamp 1.25 is used), walk_wired's IMU-blind zeroing, the brain's
heading prediction from the gyro (compensation, off by default in walk_wired), and the real loop's 18 to 25 ms tick
(the sim's dt is the env step, 0.02 s).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass as _dataclass

import torch

from mjlab.utils.lab_api.math import wrap_to_pi

from mjlab_microduck.heading_hold import (BRAIN_IMU_AGE_MAX, BrainTurnLaw, HeadingHoldVelocityCommand,
                                          HeadingHoldVelocityCommandCfg)
from mjlab_microduck.tasks.mdp import UniformPoseCommand, UniformPoseCommandCfg, VelocityCommandCommandOnlyCfg

QUIET_LIN = 0.05  # m/s, base linear speed in the plane
QUIET_ANG = 0.10  # rad/s, base angular speed (3D norm)
DWELL_S = (1.0, 4.0)
MAX_WAIT_S = (4.0, 8.0)  # --settled-start-max-wait: zero-command time after which the press starts, quiet or not
STAT_NAMES = ("settled_presses_per_episode", "settled_timeout_share", "settled_mean_wait_s")
HOLD_S = (2.0, 6.0)
PRESS_VX = 0.25
PRESS_BACK_VX = (-0.2, -0.4)  # s2_routine.py back presses
PRESS_WZ = (0.5, 1.0)
KINDS = ("forward", "back", "left", "right")
HEAD_DEFAULT_PITCH = 0.3491  # microduck_constants HOME head_pitch
HEAD_RANGE = (1.10, 1.10, 1.40, 0.31)  # walk_brain.py HEAD_RANGE, [neck_pitch, head_pitch, head_yaw, head_roll]
HEAD_ALPHA = 0.2  # walk_brain.py HEAD_ALPHA
PHONE_PITCH_ABS = (-0.75, 0.9)
PHONE_YAW_MAX = 0.6
PHONE_MIN_DELTA = 0.25
HEAD_REDRAW_AFTER_RELEASE_S = 1.0
HEAD_LEAD_S = 1.0
PATHS = ("raw", "deployed")
WAIT, PRESS = 0, 1
# near-ball bucket (--near-press-share)
NEAR_KINDS = ("near_forward", "near_left", "near_right", "near_turn_left", "near_turn_right")
NEAR_VX = (0.04, 0.12)  # m/s
NEAR_VY = (0.04, 0.10)  # m/s
NEAR_WZ = (0.15, 0.50)  # rad/s, in place
NEAR_HOLD_S = (0.4, 1.6)
NEAR_DWELL_S = (0.5, 2.0)
HEAD_DEFAULT_NECK = 0.3491  # microduck_constants HOME neck_pitch
NEAR_LOOK_P = 0.7
NEAR_NECK_ABS = -0.75  # approach.py NEAR_HEAD neck_pitch
NEAR_HEAD_PITCH_ABS = (0.5, 1.45)  # seepick.py looks .. approach.py NEAR_HEAD head_pitch
NEAR_POS_W, NEAR_YAW_W = 2.0, 1.0
NEAR_POSE_SIGMA = (0.03, 0.10)  # m, rad (--near-pose-sigma)
NEAR_POSE_WEIGHT = 1.0  # --near-pose-weight
NEAR_SAMPLE_AFTER_RELEASE_S = 1.0
NEAR_STAT_NAMES = ("near_presses_per_episode", "near_pos_err_m", "near_yaw_err_rad")
# --near-back (battery-walk N2, default off): a sixth kind near_back, vx -U NEAR_BACK_VX, and forward widened to
# NEAR_BACK_VX as well, so backward is half of the vx presses (brief 2026-11-28: |vx| 0.04-0.15, backward >= 40 %)
NEAR_BACK_KINDS = NEAR_KINDS + ("near_back",)
NEAR_BACK_VX = (0.04, 0.15)


def _pitch_delta_range():
    lo = max(PHONE_PITCH_ABS[0] - HEAD_DEFAULT_PITCH, -HEAD_RANGE[1])
    hi = min(PHONE_PITCH_ABS[1] - HEAD_DEFAULT_PITCH, HEAD_RANGE[1])
    return lo, hi


def draw_near_twist(n: int, device, back: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """(want (n, 3), kind (n,) index into NEAR_KINDS): the five kinds in equal shares, one nonzero component each.
    No backward kind unless back (--near-back): then NEAR_BACK_KINDS, six in equal shares, |vx| U NEAR_BACK_VX."""
    kinds = NEAR_BACK_KINDS if back else NEAR_KINDS
    kind = torch.randint(0, len(kinds), (n,), device=device)
    vx = torch.empty(n, device=device).uniform_(*(NEAR_BACK_VX if back else NEAR_VX))
    vy = torch.empty(n, device=device).uniform_(*NEAR_VY)
    wz = torch.empty(n, device=device).uniform_(*NEAR_WZ)
    zero = torch.zeros(n, device=device)
    want = torch.zeros(n, 3, device=device)
    want[:, 0] = torch.where(kind == 0, vx, torch.where(kind == 5, -vx, zero))
    want[:, 1] = torch.where(kind == 1, vy, torch.where(kind == 2, -vy, zero))
    want[:, 2] = torch.where(kind == 3, wz, torch.where(kind == 4, -wz, zero))
    return want, kind


def near_look_down(n: int, device) -> torch.Tensor:
    """(n, 4) head deltas of the look-down pose: neck NEAR_NECK_ABS, head pitch U NEAR_HEAD_PITCH_ABS, as walk_brain.py
    Brain.head_target converts and clips them."""
    out = torch.zeros(n, 4, device=device)
    out[:, 0] = NEAR_NECK_ABS - HEAD_DEFAULT_NECK
    out[:, 1] = torch.empty(n, device=device).uniform_(*NEAR_HEAD_PITCH_ABS) - HEAD_DEFAULT_PITCH
    rng = torch.tensor(HEAD_RANGE, device=device)
    return torch.maximum(torch.minimum(out, rng), -rng)


def integrate_target(xy: torch.Tensor, yaw: torch.Tensor, twist: torch.Tensor, dt: float):
    """One tick of the near target: yaw_t += wz dt; (x_t, y_t) += Rz(yaw_t) (vx, vy) dt. Returns (xy, yaw)."""
    yaw = yaw + twist[:, 2] * dt
    c, s = torch.cos(yaw), torch.sin(yaw)
    vx, vy = twist[:, 0], twist[:, 1]
    return xy + torch.stack([c * vx - s * vy, s * vx + c * vy], dim=1) * dt, yaw


def near_pose_value(pos_err2: torch.Tensor, yaw_err: torch.Tensor, sigma=NEAR_POSE_SIGMA) -> torch.Tensor:
    """NEAR_POS_W exp(-|dp|^2 / s_p^2) + NEAR_YAW_W exp(-dyaw^2 / s_y^2)."""
    sp, sy = float(sigma[0]), float(sigma[1])
    return NEAR_POS_W * torch.exp(-pos_err2 / sp ** 2) + NEAR_YAW_W * torch.exp(-yaw_err ** 2 / sy ** 2)


def near_pose_reward(env, command_name: str = "twist") -> torch.Tensor:
    """Reward term near_pose: the twist term's near_pose_value() (0 outside near envs)."""
    return env.command_manager.get_term(command_name).near_reward()


class PressVelocityCommand(HeadingHoldVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.is_settled_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.is_head_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.quiet_t = torch.zeros(n, device=dev)
        self.wait_t = torch.zeros(n, device=dev)
        self.press_t = torch.zeros(n, device=dev)
        self.dwell = torch.zeros(n, device=dev)
        self.hold = torch.zeros(n, device=dev)
        self.kind = torch.zeros(n, dtype=torch.long, device=dev)
        self.want = torch.zeros(n, 3, device=dev)
        self.delivered = torch.zeros(n, 3, device=dev)
        self.had_press = torch.zeros(n, dtype=torch.bool, device=dev)
        self.head_set = torch.zeros(n, dtype=torch.bool, device=dev)
        self.head_set_t = torch.zeros(n, device=dev)
        self.head_target = torch.zeros(n, 4, device=dev)
        self.head_out = torch.zeros(n, 4, device=dev)
        self.press_count = torch.zeros(n, dtype=torch.long, device=dev)  # presses in the current episode
        self.zero_t = torch.zeros(n, device=dev)  # time the delivered twist has been exactly zero (this wait)
        self.max_wait = torch.zeros(n, device=dev)
        # near-ball bucket
        self.is_near_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.head_active = torch.zeros(n, dtype=torch.bool, device=dev)  # rows whose head command this term sets
        self._head_seed = torch.zeros(n, dtype=torch.bool, device=dev)  # deployed EMA starts from the head term's row
        self.near_xy = torch.zeros(n, 2, device=dev)
        self.near_yaw = torch.zeros(n, device=dev)
        self._near_anchor_pending = torch.zeros(n, dtype=torch.bool, device=dev)
        self._near_sample_pending = torch.zeros(n, dtype=torch.bool, device=dev)
        self._near_last = torch.zeros(n, device=dev)  # last near_pose value (unweighted)
        self.reset_press_stats()
        self.law = BrainTurnLaw(n, dev)
        self.yaw_hist = torch.zeros(n, BRAIN_IMU_AGE_MAX + 1, device=dev)
        self.yaw_age = torch.zeros(n, dtype=torch.long, device=dev)
        self._yaw_pending = torch.zeros(n, dtype=torch.bool, device=dev)

    # --- selection -------------------------------------------------------------------------------------------------
    def _hold_excluded(self, env_ids) -> torch.Tensor:
        return self.is_settled_env[env_ids]

    def reset(self, env_ids):
        if isinstance(env_ids, torch.Tensor) and len(env_ids) > 0:
            n = len(env_ids)
            ended = env_ids[self.is_settled_env[env_ids]]  # episodes of settled envs that end here
            self._st_episodes += len(ended)
            self._st_ep_presses += int(self.press_count[ended].sum())
            ended_near = env_ids[self.is_near_env[env_ids]]
            self._nr_episodes += len(ended_near)
            self._nr_ep_presses += int(self.press_count[ended_near].sum())
            self.press_count[env_ids] = 0
            self.zero_t[env_ids] = 0.0
            self.max_wait[env_ids] = torch.empty(n, device=self.device).uniform_(*self.cfg.settled_max_wait)
            s = float(self.cfg.settled_start_share)
            settled = torch.rand(n, device=self.device) < s
            self.is_settled_env[env_ids] = settled
            h = float(self.cfg.phone_head_share)
            self.is_head_env[env_ids] = settled & (torch.rand(n, device=self.device) < h)
            q = float(self.cfg.near_press_share)
            near = (settled & (torch.rand(n, device=self.device) < q)) if q > 0.0 else torch.zeros_like(settled)
            self.is_near_env[env_ids] = near
            self.phase[env_ids] = WAIT
            self.quiet_t[env_ids] = 0.0
            self.wait_t[env_ids] = 0.0
            self.press_t[env_ids] = 0.0
            self.dwell[env_ids] = torch.empty(n, device=self.device).uniform_(*DWELL_S)
            if q > 0.0 and near.any():
                nid = env_ids[near]
                self.dwell[nid] = torch.empty(len(nid), device=self.device).uniform_(*NEAR_DWELL_S)
            self.want[env_ids] = 0.0
            self.delivered[env_ids] = 0.0
            self.had_press[env_ids] = False
            self.head_set[env_ids] = False
            self.head_target[env_ids] = 0.0
            self.head_out[env_ids] = 0.0
            self.head_active[env_ids] = False
            self.law.reset(env_ids)
            self._yaw_pending[env_ids] = True
            self._near_anchor_pending[env_ids] = near
            self._near_sample_pending[env_ids] = False
            self._near_last[env_ids] = 0.0
            self._set_head(env_ids[self.is_head_env[env_ids] | near])
            self._head_seed[env_ids] = False  # an episode starts from the default head (delta 0)
        return super().reset(env_ids)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        sid = env_ids[self.is_settled_env[env_ids]]
        if len(sid) == 0:
            return
        self.is_standing_env[sid] = False
        self.is_heading_hold_env[sid] = False
        self.is_press_speed_env[sid] = False
        self.is_world_env[sid] = False
        self.vel_command_b[sid] = self.delivered[sid]
        self.vel_command_w[sid] = self.delivered[sid]

    # --- head ------------------------------------------------------------------------------------------------------
    def _set_head(self, ids) -> None:
        n = len(ids)
        if n == 0:
            return
        tgt = torch.zeros(n, 4, device=self.device)
        pitch = torch.rand(n, device=self.device) < 0.5
        lo, hi = _pitch_delta_range()
        m = PHONE_MIN_DELTA
        neg, pos = (-m) - lo, hi - m  # lengths of [lo, -m] and [m, hi]
        u = torch.rand(n, device=self.device) * (neg + pos)
        dp = torch.where(u < neg, lo + u, m + (u - neg))
        sgn = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        dy = sgn * torch.empty(n, device=self.device).uniform_(m, PHONE_YAW_MAX)
        tgt[:, 1] = torch.where(pitch, dp, torch.zeros_like(dp))
        tgt[:, 2] = torch.where(pitch, torch.zeros_like(dy), dy)
        rng = torch.tensor(HEAD_RANGE, device=self.device)
        tgt = torch.maximum(torch.minimum(tgt, rng), -rng)
        active = self.is_head_env[ids].clone()
        if float(self.cfg.near_press_share) > 0.0:
            # near envs: the look-down pose with probability NEAR_LOOK_P, else today's draw (phone or stock)
            look = self.is_near_env[ids] & (torch.rand(n, device=self.device) < NEAR_LOOK_P)
            tgt[look] = near_look_down(int(look.sum()), self.device)
            active |= look
        self._head_seed[ids] = active & ~self.head_active[ids]
        self.head_active[ids] = active
        self.head_target[ids] = tgt
        self.head_set[ids] = True
        self.head_set_t[ids] = self.wait_t[ids]

    def head_command(self, current: torch.Tensor) -> torch.Tensor:
        """The head delta this term sets (phone-head envs, near envs on a look-down draw; rows of the head term's
        command); other rows unchanged."""
        out = current.clone()
        hid = self.head_active
        if self.cfg.press_path == "deployed":
            seed = self._head_seed & hid
            if seed.any():  # the EMA starts from the head command the env had (the stock draw), as on the robot
                self.head_out[seed] = current[seed] + HEAD_ALPHA * (self.head_target[seed] - current[seed])
                self._head_seed[seed] = False
            out[hid] = self.head_out[hid]
        else:
            out[hid] = self.head_target[hid]
        return out

    # --- per tick ---------------------------------------------------------------------------------------------------
    def _draw_press(self, ids) -> None:
        n = len(ids)
        dev = self.device
        kind = torch.randint(0, len(KINDS), (n,), device=dev)
        big = torch.rand(n, device=dev) < 0.5
        ones, zero = torch.ones(n, device=dev), torch.zeros(n, device=dev)
        wz = torch.where(big, ones * PRESS_WZ[1], ones * PRESS_WZ[0])
        back = torch.where(torch.rand(n, device=dev) < 0.5, ones * PRESS_BACK_VX[0], ones * PRESS_BACK_VX[1])
        want = torch.zeros(n, 3, device=dev)
        want[:, 0] = torch.where(kind == 0, ones * PRESS_VX, torch.where(kind == 1, back, zero))
        want[:, 2] = torch.where(kind == 2, wz, torch.where(kind == 3, -wz, zero))
        hold = torch.empty(n, device=dev).uniform_(*HOLD_S)
        if float(self.cfg.near_press_share) > 0.0:
            near = self.is_near_env[ids]
            k = int(near.sum())
            if k:
                nw, nk = draw_near_twist(k, dev, back=bool(getattr(self.cfg, "near_back", False)))
                want[near] = nw
                kind[near] = len(KINDS) + nk  # near kinds are KINDS + NEAR_KINDS indices
                hold[near] = torch.empty(k, device=dev).uniform_(*NEAR_HOLD_S)
                nid = ids[near]
                self._near_anchor(nid)  # the target starts where the robot is when the press starts
        self.kind[ids] = kind
        self.want[ids] = want
        self.hold[ids] = hold
        self.press_t[ids] = 0.0
        self.phase[ids] = PRESS
        self.press_count[ids] += 1
        if self.cfg.press_path == "deployed":
            self.yaw_age[ids] = torch.randint(0, BRAIN_IMU_AGE_MAX + 1, (n,), device=dev)
            t = float(self.cfg.heading_hold_trim)
            self.law.trim[ids] = (torch.empty(n, device=dev).uniform_(-t, t) if t > 0.0
                                  else torch.zeros(n, device=dev))

    # --- near target pose -------------------------------------------------------------------------------------------
    def _base_pose(self, ids):
        """Base position in the plane (root link, world) and the true heading (the heading the turn law reads)."""
        return self.robot.data.root_link_pos_w[ids, :2], self.robot.data.heading_w[ids]

    def _near_anchor(self, ids) -> None:
        if len(ids):
            self.near_xy[ids], self.near_yaw[ids] = self._base_pose(ids)

    def near_errors(self, ids):
        """(|p_xy - p_t|^2, wrap(yaw - yaw_t)) for ids."""
        xy, yaw = self._base_pose(ids)
        return ((xy - self.near_xy[ids]) ** 2).sum(dim=1), wrap_to_pi(yaw - self.near_yaw[ids])

    def near_reward(self) -> torch.Tensor:
        """near_pose value per env (unweighted; 0 outside near envs)."""
        out = torch.zeros(self.num_envs, device=self.device)
        nid = self.is_near_env.nonzero(as_tuple=False).flatten()
        if len(nid):
            e2, ey = self.near_errors(nid)
            out[nid] = near_pose_value(e2, ey, self.cfg.near_pose_sigma)
        self._near_last = out
        return out

    def _near_sample(self, ids) -> None:
        """Record the pose error of ids (a release 1 s ago, or a press starting sooner) and clear their pending flag."""
        if len(ids) == 0:
            return
        e2, ey = self.near_errors(ids)
        self._nr_pos_sum += float(e2.sqrt().sum())
        self._nr_yaw_sum += float(ey.abs().sum())
        self._nr_samples += len(ids)
        self._near_sample_pending[ids] = False

    def quiet(self, ids) -> torch.Tensor:
        lin = torch.linalg.vector_norm(self.robot.data.root_link_lin_vel_b[ids, :2], dim=1)
        ang = torch.linalg.vector_norm(self.robot.data.root_link_ang_vel_b[ids], dim=1)
        return (lin < QUIET_LIN) & (ang < QUIET_ANG) & (self.delivered[ids] == 0.0).all(dim=1)

    def _update_command(self) -> None:
        super()._update_command()
        dt = self._dt
        deployed = self.cfg.press_path == "deployed"
        near_on = float(self.cfg.near_press_share) > 0.0
        if deployed and dt > 0.0:
            self.yaw_hist = torch.cat([self.robot.data.heading_w[:, None], self.yaw_hist[:, :-1]], dim=1)
        if self._yaw_pending.any():
            pend = self._yaw_pending
            self.yaw_hist[pend] = self.robot.data.heading_w[pend][:, None].expand(-1, self.yaw_hist.shape[1])
            self._yaw_pending[pend] = False
        if self._near_anchor_pending.any():  # episode start: the pose after mjlab's sim.forward(), not the ended one
            self._near_anchor(self._near_anchor_pending.nonzero(as_tuple=False).flatten())
            self._near_anchor_pending[:] = False
        sid = self.is_settled_env.nonzero(as_tuple=False).flatten()
        if len(sid) == 0:
            return
        if dt > 0.0:
            ph = self.phase[sid]
            # press running: count, release at the end of the hold
            pid = sid[ph == PRESS]
            if len(pid):
                self.press_t[pid] += dt
                rel = pid[self.press_t[pid] >= self.hold[pid]]
                if len(rel):
                    self.want[rel] = 0.0
                    self.phase[rel] = WAIT
                    self.wait_t[rel] = 0.0
                    self.quiet_t[rel] = 0.0
                    self.dwell[rel] = torch.empty(len(rel), device=self.device).uniform_(*DWELL_S)
                    self.zero_t[rel] = 0.0
                    self.max_wait[rel] = torch.empty(len(rel), device=self.device).uniform_(*self.cfg.settled_max_wait)
                    self.had_press[rel] = True
                    self.head_set[rel] = False
                    if near_on:
                        nrel = rel[self.is_near_env[rel]]
                        if len(nrel):
                            self.dwell[nrel] = torch.empty(len(nrel), device=self.device).uniform_(*NEAR_DWELL_S)
                            self._near_sample_pending[nrel] = True
            # waiting (envs released this tick start waiting next tick)
            wid = sid[ph == WAIT]
            if len(wid):
                self.wait_t[wid] += dt
                q = self.quiet(wid)
                self.quiet_t[wid] = torch.where(q, self.quiet_t[wid] + dt, torch.zeros_like(self.quiet_t[wid]))
                if near_on:  # the pose error 1 s after a release
                    due = wid[self._near_sample_pending[wid] & (self.wait_t[wid] >= NEAR_SAMPLE_AFTER_RELEASE_S - 1e-6)]
                    self._near_sample(due)
                drawn = self.is_head_env[wid] | self.is_near_env[wid]
                redraw = wid[drawn & ~self.head_set[wid]
                             & (~self.had_press[wid] | (self.wait_t[wid] >= HEAD_REDRAW_AFTER_RELEASE_S))]
                self._set_head(redraw)
                head_ok = ~self.is_head_env[wid] | (self.head_set[wid]
                                                     & (self.wait_t[wid] - self.head_set_t[wid] >= HEAD_LEAD_S))
                zero = (self.delivered[wid] == 0.0).all(dim=1)
                self.zero_t[wid] = torch.where(zero, self.zero_t[wid] + dt, torch.zeros_like(self.zero_t[wid]))
                by_quiet = self.quiet_t[wid] >= self.dwell[wid]
                by_time = ~by_quiet & (self.zero_t[wid] >= self.max_wait[wid])
                ok = (by_quiet | by_time) & head_ok
                go = wid[ok]
                if len(go):
                    self._st_starts += len(go)
                    self._st_timeouts += int((by_time & ok).sum())
                    self._st_wait_sum += float(self.wait_t[go].sum())
                    if near_on:  # a press starting before the 1 s sample: the error now
                        self._near_sample(go[self._near_sample_pending[go]])
                    self._draw_press(go)
            if deployed:
                yaw = self.yaw_hist[sid].gather(1, self.yaw_age[sid][:, None]).squeeze(1)
                self.delivered[sid] = self.law.step(sid, self.want[sid], yaw, dt)
                hid = sid[self.head_active[sid]]
                self.head_out[hid] += HEAD_ALPHA * (self.head_target[hid] - self.head_out[hid])
            else:
                self.delivered[sid] = self.want[sid]
                self.head_out[sid] = self.head_target[sid]
            if near_on:  # the target moves with the twist the policy sees from this tick on
                nid = sid[self.is_near_env[sid]]
                if len(nid):
                    self.near_xy[nid], self.near_yaw[nid] = integrate_target(
                        self.near_xy[nid], self.near_yaw[nid], self.delivered[nid], dt)
        self.is_standing_env[sid] = False
        self.vel_command_b[sid] = self.delivered[sid]
        self.vel_command_w[sid] = self.delivered[sid]

    def tick_stats(self) -> dict:
        out = super().tick_stats()
        s = self.is_settled_env
        out["settled_share"] = float(s.float().mean())
        if s.any():
            out["settled_pressing"] = float((self.phase[s] == PRESS).float().mean())
            out["settled_presses_mean"] = float(self.press_count[s].float().mean())
        out.update(self.press_stats())
        if float(self.cfg.near_press_share) > 0.0:
            nr = self.is_near_env
            out["near_share"] = float(nr.float().mean())
            w = float(self.cfg.near_pose_weight)
            out["near_pose_reward_per_s"] = float(self._near_last[nr].mean()) * w if nr.any() else float("nan")
            out.update(self.near_stats())
        return out

    @property
    def window_stats(self) -> tuple[str, ...]:
        """tick_stats keys that are already window means: the worker reports their last value per metrics row (not the
        mean over ticks) and then calls reset_near_stats()."""
        return NEAR_STAT_NAMES if float(self.cfg.near_press_share) > 0.0 else ()

    def reset_near_stats(self) -> None:
        self._nr_episodes, self._nr_ep_presses = 0, 0
        self._nr_pos_sum, self._nr_yaw_sum, self._nr_samples = 0.0, 0.0, 0

    def near_stats(self) -> dict:
        """NEAR_STAT_NAMES since the last reset_near_stats(): presses per ended near episode (before one has ended: the
        running near episodes' presses so far), mean |p - p_t| (m) and |yaw - yaw_t| (rad) 1 s after each release or at
        the next press start if sooner. NaN where the window holds no event."""
        nan = float("nan")
        if self._nr_episodes:
            per_ep = self._nr_ep_presses / self._nr_episodes
        else:
            nr = self.is_near_env
            per_ep = float(self.press_count[nr].float().mean()) if nr.any() else nan
        k = self._nr_samples
        return dict(near_presses_per_episode=per_ep, near_pos_err_m=self._nr_pos_sum / k if k else nan,
                    near_yaw_err_rad=self._nr_yaw_sum / k if k else nan)

    def reset_press_stats(self) -> None:
        """Start a new statistics window (the worker may call it once per iteration; otherwise since env creation)."""
        self._st_episodes, self._st_ep_presses = 0, 0
        self._st_starts, self._st_timeouts, self._st_wait_sum = 0, 0, 0.0
        self.reset_near_stats()

    def press_stats(self) -> dict:
        """STAT_NAMES over the window: presses per ended settled episode (before any episode has ended: the running
        episodes' presses so far), share of press starts by the max-wait limit, mean wait (s) from release or episode
        start to the press. NaN where the window holds no event."""
        nan = float("nan")
        if self._st_episodes:
            per_ep = self._st_ep_presses / self._st_episodes
        else:
            s = self.is_settled_env
            per_ep = float(self.press_count[s].float().mean()) if s.any() else nan
        return dict(settled_presses_per_episode=per_ep,
                    settled_timeout_share=self._st_timeouts / self._st_starts if self._st_starts else nan,
                    settled_mean_wait_s=self._st_wait_sum / self._st_starts if self._st_starts else nan)


@_dataclass(kw_only=True)
class PressVelocityCommandCfg(HeadingHoldVelocityCommandCfg):
    settled_start_share: float = 0.0
    press_path: str = "raw"
    phone_head_share: float = 0.0
    settled_max_wait: tuple[float, float] = MAX_WAIT_S
    near_press_share: float = 0.0
    near_pose_sigma: tuple[float, float] = NEAR_POSE_SIGMA
    near_pose_weight: float = NEAR_POSE_WEIGHT
    near_back: bool = False

    def build(self, env) -> PressVelocityCommand:
        return PressVelocityCommand(self, env)


class PhoneHeadPoseCommand(UniformPoseCommand):
    """today's head sampling for every env; the twist term's phone-head envs get its head delta instead."""

    def _twist(self):
        return self._env.command_manager.get_term(self.cfg.twist_command_name)

    def _apply(self) -> None:
        twist = self._twist()
        if hasattr(twist, "head_command"):
            self._command[:] = twist.head_command(self._command)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self._apply()

    def _update_command(self) -> None:
        self._apply()


@_dataclass(kw_only=True)
class PhoneHeadPoseCommandCfg(UniformPoseCommandCfg):
    twist_command_name: str = "twist"

    def build(self, env) -> PhoneHeadPoseCommand:
        return PhoneHeadPoseCommand(self, env)


# --- worker interface ------------------------------------------------------------------------------------------------
def add_press_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--settled-start-share", type=float, default=0.0,
                        help="share of envs whose twist is a press after a quiet stand (default 0 = off)")
    parser.add_argument("--press-path", choices=PATHS, default="raw",
                        help="raw = step (default); deployed = walk_wired EMA + walk_brain turn law (settled envs)")
    parser.add_argument("--phone-head-share", type=float, default=0.0,
                        help="share of the settled envs with the phone's one-joint head pose (default 0 = off)")
    parser.add_argument("--settled-start-max-wait", type=float, nargs=2, default=list(MAX_WAIT_S), metavar=("LO", "HI"),
                        help="settled envs: the press starts once the twist has been zero this long (drawn per "
                             "cycle in [LO, HI] s), quiet or not (default 4 8)")
    parser.add_argument("--near-press-share", type=float, default=0.0,
                        help="share of the settled envs whose presses are small near-ball moves with the near_pose "
                             "reward (needs --settled-start-share > 0 and --press-path deployed; default 0 = off)")
    parser.add_argument("--near-pose-sigma", type=float, nargs=2, default=list(NEAR_POSE_SIGMA), metavar=("M", "RAD"),
                        help="near_pose reward Gaussian widths: position (m) and yaw (rad) (default 0.03 0.10)")
    parser.add_argument("--near-pose-weight", type=float, default=NEAR_POSE_WEIGHT,
                        help="near_pose reward weight (times the value per s; default 1.0)")
    parser.add_argument("--near-back", action="store_true",
                        help="near presses add a backward kind (vx -0.04..-0.15) and forward widens to 0.04..0.15 "
                             "(needs --near-press-share > 0)")


def _check(args) -> None:
    s, h, p = float(args.settled_start_share), float(args.phone_head_share), args.press_path
    if not 0.0 <= s <= 1.0:
        raise SystemExit("--settled-start-share is a share in [0, 1]")
    if not 0.0 <= h <= 1.0:
        raise SystemExit("--phone-head-share is a share in [0, 1]")
    if p not in PATHS:
        raise SystemExit(f"--press-path {p!r}: choose from {PATHS}")
    if (p != "raw" or h > 0.0) and s == 0.0:
        raise SystemExit("--press-path deployed and --phone-head-share act on settled envs: need --settled-start-share > 0")
    lo, hi = _max_wait(args)
    if not 0.0 < lo <= hi:
        raise SystemExit("--settled-start-max-wait needs 0 < LO <= HI")
    if (lo, hi) != MAX_WAIT_S and s == 0.0:
        raise SystemExit("--settled-start-max-wait needs --settled-start-share > 0")
    q, (sp, sy), w = _near(args)
    if not 0.0 <= q <= 1.0:
        raise SystemExit("--near-press-share is a share in [0, 1]")
    if q > 0.0 and (s == 0.0 or p != "deployed"):
        raise SystemExit("--near-press-share acts on settled envs through the deployed path: need "
                         "--settled-start-share > 0 and --press-path deployed")
    if not (sp > 0.0 and sy > 0.0):
        raise SystemExit("--near-pose-sigma needs two widths > 0 (m, rad)")
    if not w > 0.0:
        raise SystemExit("--near-pose-weight must be > 0")
    if getattr(args, "near_back", False) and q == 0.0:
        raise SystemExit("--near-back needs --near-press-share > 0")
    if q == 0.0 and ((sp, sy) != NEAR_POSE_SIGMA or w != NEAR_POSE_WEIGHT):
        raise SystemExit("--near-pose-sigma / --near-pose-weight need --near-press-share > 0")


def _max_wait(args) -> tuple[float, float]:
    v = getattr(args, "settled_start_max_wait", None) or MAX_WAIT_S
    return float(v[0]), float(v[1])


def _near(args) -> tuple[float, tuple[float, float], float]:
    """(share, (sigma_m, sigma_rad), weight); defaults when the namespace lacks the near flags."""
    q = float(getattr(args, "near_press_share", 0.0) or 0.0)
    sg = getattr(args, "near_pose_sigma", None) or NEAR_POSE_SIGMA
    w = getattr(args, "near_pose_weight", None)
    return q, (float(sg[0]), float(sg[1])), float(NEAR_POSE_WEIGHT if w is None else w)


def _active(args) -> bool:
    return float(args.settled_start_share) > 0.0


def apply_press_options(env_cfg, args) -> dict | None:
    """Swap in the press command (and, with a head share, the phone head term). All options off: nothing changes,
    returns None. Call after the env cfg is built and the robot conditions (and heading hold) are applied."""
    _check(args)
    if not _active(args):
        return None
    old = env_cfg.commands["twist"]
    assert isinstance(old, VelocityCommandCommandOnlyCfg), type(old)
    q, sigma, w = _near(args)
    near_kw = dict(near_press_share=q, near_pose_sigma=sigma, near_pose_weight=w) if q > 0.0 else {}
    if q > 0.0 and getattr(args, "near_back", False):
        near_kw["near_back"] = True
    env_cfg.commands["twist"] = PressVelocityCommandCfg(
        **vars(old), settled_start_share=float(args.settled_start_share), press_path=args.press_path,
        phone_head_share=float(args.phone_head_share), settled_max_wait=_max_wait(args), **near_kw)
    if float(args.phone_head_share) > 0.0 or q > 0.0:
        oh = env_cfg.commands["head_pose"]
        assert type(oh) is UniformPoseCommandCfg, type(oh)
        env_cfg.commands["head_pose"] = PhoneHeadPoseCommandCfg(**vars(oh), twist_command_name="twist")
    if q > 0.0:
        from mjlab.managers import RewardTermCfg
        assert "near_pose" not in env_cfg.rewards
        assert getattr(env_cfg, "scale_rewards_by_dt", True), "near_pose's weight convention assumes dt-scaled rewards"
        env_cfg.rewards["near_pose"] = RewardTermCfg(func=near_pose_reward, weight=w,
                                                     params={"command_name": "twist"})
    rec = press_record(args)
    env_cfg.__dict__["_press_record"] = rec
    return rec


def press_record(args) -> dict:
    s, h, p = float(args.settled_start_share), float(args.phone_head_share), args.press_path
    rec = dict(settled_start_share=s, press_path=p, phone_head_share=h)
    if s <= 0.0:
        return rec
    lo, hi = _pitch_delta_range()
    rec.update(
        quiet=dict(lin_mps=QUIET_LIN, ang_radps=QUIET_ANG, command_exactly_zero=True,
                   source="robot gyro_body 3D norm, s2-routine slices: quiet p99 0.008, max 0.019; press p50 0.38"),
        dwell_s=list(DWELL_S), hold_s=list(HOLD_S), max_wait_s=list(_max_wait(args)),
        stats=dict(names=list(STAT_NAMES), where="PressVelocityCommand.tick_stats() / press_stats(); window since "
                   "env creation or the last reset_press_stats()"),
        presses=dict(kinds=list(KINDS), shares="equal", forward_vx=PRESS_VX, back_vx=list(PRESS_BACK_VX),
                     turn_in_place_wz=list(PRESS_WZ)),
        delivery=("raw step" if p == "raw" else
                  "heading_hold.BrainTurnLaw: walk_wired EMA 0.2, walk_brain turn law (KP 3, KI 2, ARC_LEAD 0.35, "
                  "walk clamp 1.0, in-place clamp 1.25), trained_command clips; heading 0-2 ticks old; trim uniform "
                  "+-heading_hold_trim per press; reward tracks the delivered twist"),
    )
    if h > 0.0:
        rec["phone_head"] = dict(share_of_settled=h, joints=["head_pitch", "head_yaw"], pitch_delta=[lo, hi],
                                 yaw_delta=[-PHONE_YAW_MAX, PHONE_YAW_MAX], min_abs_delta=PHONE_MIN_DELTA,
                                 others="exactly 0", lead_s=HEAD_LEAD_S,
                                 redraw_after_release_s=HEAD_REDRAW_AFTER_RELEASE_S,
                                 smoothing="EMA 0.2 (walk_brain HEAD_ALPHA)" if p == "deployed" else "step")
    q, (sp, sy), w = _near(args)
    rec["near_press_share"] = q
    if q > 0.0:
        rec["near"] = dict(
            share_of_settled=q, kinds=list(NEAR_BACK_KINDS if getattr(args, "near_back", False) else NEAR_KINDS),
            shares="equal", one_nonzero_component=True,
            vx_abs=list(NEAR_BACK_VX if getattr(args, "near_back", False) else NEAR_VX), vy_abs=list(NEAR_VY), wz_abs_in_place=list(NEAR_WZ), hold_s=list(NEAR_HOLD_S),
            dwell_s=list(NEAR_DWELL_S), quiet_and_max_wait="as the settled presses", delivery="deployed BrainTurnLaw",
            head=dict(look_down_p=NEAR_LOOK_P, neck_pitch_abs=NEAR_NECK_ABS, head_pitch_abs=list(NEAR_HEAD_PITCH_ABS),
                      defaults=dict(neck_pitch=HEAD_DEFAULT_NECK, head_pitch=HEAD_DEFAULT_PITCH),
                      clip=list(HEAD_RANGE), else_draw="today's (phone head for phone-head envs, else stock uniform)",
                      smoothing="EMA 0.2 (walk_brain HEAD_ALPHA)", lead_rule="phone-head envs only"),
            reward=dict(term="near_pose", weight=w, pos_w=NEAR_POS_W, yaw_w=NEAR_YAW_W, sigma_m=sp, sigma_rad=sy,
                        value="pos_w exp(-|p_xy - p_t|^2 / sigma_m^2) + yaw_w exp(-wrap(yaw - yaw_t)^2 / sigma_rad^2)",
                        target="base root position and true heading at episode reset and each press start; "
                               "integrates the delivered twist: yaw_t += wz dt, p_t += Rz(yaw_t) (vx, vy) dt",
                        envs="near envs only (0 elsewhere)"),
            stats=dict(names=list(NEAR_STAT_NAMES) + ["near_share", "near_pose_reward_per_s"],
                       sample_after_release_s=NEAR_SAMPLE_AFTER_RELEASE_S,
                       window="since the previous metrics row (worker calls reset_near_stats)"))
    return rec
