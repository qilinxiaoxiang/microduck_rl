"""Small-step tracking variants (battery-walk stage N2, 2026-11-28). All off by default: apply_small_step_options
changes nothing unless --track-variant is not stock or --reset-action-std / --step-stop-iter is given.

Why: bw-s3-wh-2 does not step at |c| <= 0.2 (robot and simulator: 2 s at 0.10 moves the body 0.1-0.2 cm, no foot
lift). Arithmetic (battery-walk-20261122/fast-20261128/reward_audit.py, REWARD-AUDIT.txt): the stock tracking kernels
put the gait's own motion inside the error: track_angular_velocity's |w_xy|^2 (roll/pitch rate while walking,
robot 0.66 rad^2/s^2 -> factor 0.26) and the yaw jitter (0.86 rad/s rms) cost a stepping robot about 1.7 of the 4.0
per s that a standing robot earns, while the linear kernel exp(-e^2/0.1) pays a standing robot 91 % at 0.10 m/s. With
air_time and action_rate added, stepping at 0.10 earns 0.35 per s LESS than standing; above about 0.2 m/s it earns more.

--track-variant
  stock  unchanged terms.
  v1     decoupled stock kernels: track_linear_velocity = exp(-|c_xy - v_xy|^2 / 0.1), track_angular_velocity =
         exp(-(c_wz - w_z)^2 / 0.5), on the base velocity averaged by an EMA of time constant --track-avg-tau
         (0.25 s, the gait's half cycle); no v_z and no |w_xy| inside the kernels (body_ang_vel, angular_momentum and
         upright still price rocking).
  v2     relative kernels on the averaged commanded components: exp(-(|e_xy| / (|c_xy| + 0.03))^2 / 0.25),
         exp(-(|e_z| / (|c_wz| + 0.10))^2 / 0.25).
  v3     v1 + reward small_progress, weight 2.0: clip(v.c / |c|^2, 0, 1) - 0.5 max(0, v.c / |c|^2 - 1.5) on the
         averaged planar velocity for |c_xy| > 0.03, and on w_z / c_wz for in-place turns |c_wz| > 0.03, |c_xy| <= 0.03.
  v4     v2 + air_time value x 1.5 (weight 3.0 -> 4.5) on envs whose command lies in 0.03 < |c_xy| + |c_wz| <= 0.20.
  v5     v2 + the same small_progress term as v3 (battery-walk stage N3, 2026-11-28).
Weights stay 2.0 / 2.0 (microduck_velocity_env_cfg.py:342-345).

--progress-weight W   weight of small_progress for v3 and v5 (default 2.0 = PROGRESS_WEIGHT, so v3 without the flag is the
  N2 config); any other value needs v3 or v5. Recorded in run_record.json under small_step.progress.weight.

--reset-action-std X   after --init-checkpoint is loaded, set the actor's action std to X (N1 sat at 0.21 the whole run;
  the from-scratch recipe starts at init_std 1.0). Applied by the worker (reset_action_std).
--step-stop-iter N / --step-stop-ratio R / --fall-stop-share F   in-job stop on the task metric: every metrics row
  carries small_disp_ratio (displacement along the command over commanded distance, summed over ticks of envs with
  0.03 < |c_xy| <= 0.20, base velocity in the command direction times dt over |c| dt), small_lift_share (share of
  those ticks with a foot in the air) and fall_share (fell_over terminations over all ended episodes in the window).
  Stop (FAILED, exit 2) at relative iteration N when small_disp_ratio < R, and at any row when fall_share > F.
--step-patience P / --step-patience-warmup W / --step-min-delta D   (2026-11-29, off by default, independent of the
  flags above) patience stop on small_disp_ratio through mjlab_microduck/train_checks.py: after W relative iterations
  (300), the run stops when the best small_disp_ratio row of the last P iterations has not beaten the best row before
  them by D (0.01); a metrics row is already a --metric-interval window, so no further smoothing. The stop is
  STOPPED_PLATEAU, not FAILED: the worker saves and exports the newest iteration and ends DONE with that reason.
  Rows with a non-finite small_disp_ratio are skipped. Divergence guard: a ratio 0.25 below this run's first row for P
  iterations ends the run as STOPPED_DIVERGED (also exported).
"""
from __future__ import annotations

import argparse

import torch

VARIANTS = ("stock", "v1", "v2", "v3", "v4", "v5")
KERNEL_OF = {"v1": "v1", "v2": "v2", "v3": "v1", "v4": "v2", "v5": "v2"}
PROGRESS_VARIANTS = ("v3", "v5")
S2_LIN, S2_ANG = 0.1, 0.5          # microduck_velocity_env_cfg.py:343, :345
REL_FLOOR_LIN, REL_FLOOR_ANG, REL_K = 0.03, 0.10, 0.25
SMALL_LO, SMALL_HI = 0.03, 0.20
PROGRESS_WEIGHT, OVERSHOOT_AT, OVERSHOOT_COST = 2.0, 1.5, 0.5
AIR_SMALL_FACTOR = 1.5


# --- pure formulas (unit tested) --------------------------------------------------------------------------------------
def kernel_lin(variant: str, cmd_xy: torch.Tensor, v_xy: torch.Tensor) -> torch.Tensor:
    e = torch.linalg.norm(cmd_xy - v_xy, dim=-1)
    if variant in ("v1", "v3"):
        return torch.exp(-e * e / S2_LIN)
    c = torch.linalg.norm(cmd_xy, dim=-1)
    return torch.exp(-(e / (c + REL_FLOOR_LIN)) ** 2 / REL_K)


def kernel_ang(variant: str, cmd_wz: torch.Tensor, w_z: torch.Tensor) -> torch.Tensor:
    e = (cmd_wz - w_z).abs()
    if variant in ("v1", "v3"):
        return torch.exp(-e * e / S2_ANG)
    return torch.exp(-(e / (cmd_wz.abs() + REL_FLOOR_ANG)) ** 2 / REL_K)


def progress_value(cmd: torch.Tensor, v_xy: torch.Tensor, w_z: torch.Tensor) -> torch.Tensor:
    """cmd (n, 3); v_xy (n, 2) averaged; w_z (n,) averaged. 0 for commands at or below SMALL_LO."""
    c_xy = torch.linalg.norm(cmd[:, :2], dim=-1)
    lin = c_xy > SMALL_LO
    turn = (~lin) & (cmd[:, 2].abs() > SMALL_LO)
    p = torch.zeros_like(c_xy)
    p = torch.where(lin, (v_xy * cmd[:, :2]).sum(-1) / c_xy.clamp(min=1e-6) ** 2, p)
    p = torch.where(turn, w_z / torch.where(turn, cmd[:, 2], torch.ones_like(p)), p)
    val = p.clamp(0.0, 1.0) - OVERSHOOT_COST * (p - OVERSHOOT_AT).clamp(min=0.0)
    return torch.where(lin | turn, val, torch.zeros_like(val))


def small_mask(cmd: torch.Tensor) -> torch.Tensor:
    tot = torch.linalg.norm(cmd[:, :2], dim=-1) + cmd[:, 2].abs()
    return (tot > SMALL_LO) & (tot <= SMALL_HI)


def ema_step(prev: torch.Tensor, x: torch.Tensor, alpha: float, fresh: torch.Tensor) -> torch.Tensor:
    out = prev + alpha * (x - prev)
    return torch.where(fresh.unsqueeze(-1), x, out) if out.dim() > 1 else torch.where(fresh, x, out)


# --- reward terms ----------------------------------------------------------------------------------------------------
class AveragedBaseVelocity:
    """EMA of the base planar linear velocity (body frame) and yaw rate, one instance per env, updated once per tick."""

    def __init__(self, env, tau: float):
        n, dev = env.num_envs, env.device
        self.alpha = min(1.0, float(env.step_dt) / float(tau))
        self.v_xy = torch.zeros(n, 2, device=dev)
        self.w_z = torch.zeros(n, device=dev)
        self.tick = -1
        self.env = env

    def update(self):
        env = self.env
        step = int(env.common_step_counter)
        if step == self.tick:
            return
        self.tick = step
        d = env.scene["robot"].data
        fresh = env.episode_length_buf <= 1
        self.v_xy = ema_step(self.v_xy, d.root_link_lin_vel_b[:, :2], self.alpha, fresh)
        self.w_z = ema_step(self.w_z, d.root_link_ang_vel_b[:, 2], self.alpha, fresh)


def _avg(env, tau):
    a = getattr(env, "_small_step_avg", None)
    if a is None:
        a = AveragedBaseVelocity(env, tau)
        env._small_step_avg = a
    a.update()
    return a


def small_track_lin(env, variant: str, tau: float, command_name: str = "twist") -> torch.Tensor:
    a = _avg(env, tau)
    cmd = env.command_manager.get_command(command_name)
    return kernel_lin(variant, cmd[:, :2], a.v_xy)


def small_track_ang(env, variant: str, tau: float, command_name: str = "twist") -> torch.Tensor:
    a = _avg(env, tau)
    cmd = env.command_manager.get_command(command_name)
    return kernel_ang(variant, cmd[:, 2], a.w_z)


def small_progress(env, tau: float, command_name: str = "twist") -> torch.Tensor:
    a = _avg(env, tau)
    return progress_value(env.command_manager.get_command(command_name), a.v_xy, a.w_z)


def make_air_small(base_func):
    def air_time_small(env, **params):
        r = base_func(env, **params)
        cmd = env.command_manager.get_command(params.get("command_name") or "twist")
        return torch.where(small_mask(cmd), r * AIR_SMALL_FACTOR, r)
    air_time_small.__name__ = "air_time_small"
    return air_time_small


# --- worker interface ------------------------------------------------------------------------------------------------
def add_small_step_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--track-variant", choices=VARIANTS, default="stock",
                        help="tracking reward variant (cmu_small_step.py; default stock = unchanged)")
    parser.add_argument("--track-avg-tau", type=float, default=0.25,
                        help="EMA time constant (s) of the base velocity the v1-v5 kernels read (default 0.25)")
    parser.add_argument("--progress-weight", type=float, default=PROGRESS_WEIGHT,
                        help=f"weight of the small_progress term for v3 and v5 (default {PROGRESS_WEIGHT})")
    parser.add_argument("--reset-action-std", type=float, default=None,
                        help="after --init-checkpoint: set the actor's action std to this value (default: keep)")
    parser.add_argument("--step-stop-iter", type=int, default=0,
                        help="relative iteration at which small_disp_ratio < --step-stop-ratio stops the run (0 = off)")
    parser.add_argument("--step-stop-ratio", type=float, default=0.2)
    parser.add_argument("--fall-stop-share", type=float, default=0.0,
                        help="stop at any metrics row whose fall_share exceeds this (0 = off)")
    parser.add_argument("--step-patience", type=int, default=0,
                        help="patience stop on small_disp_ratio: iterations without improvement (0 = off)")
    parser.add_argument("--step-patience-warmup", type=int, default=300,
                        help="relative iterations before the patience stop may fire (default 300)")
    parser.add_argument("--step-min-delta", type=float, default=0.01,
                        help="improvement of small_disp_ratio that counts for the patience stop (default 0.01)")


def check_small_step_args(args) -> None:
    if args.track_avg_tau <= 0.0:
        raise SystemExit("--track-avg-tau must be > 0")
    if args.track_avg_tau != 0.25 and args.track_variant == "stock":
        raise SystemExit("--track-avg-tau needs --track-variant v1..v5")
    pw = getattr(args, "progress_weight", PROGRESS_WEIGHT)
    if not pw > 0.0:
        raise SystemExit("--progress-weight must be > 0")
    if pw != PROGRESS_WEIGHT and args.track_variant not in PROGRESS_VARIANTS:
        raise SystemExit("--progress-weight needs --track-variant v3 or v5")
    if args.reset_action_std is not None and not (0.0 < args.reset_action_std <= 2.0):
        raise SystemExit("--reset-action-std must lie in (0, 2]")
    if args.reset_action_std is not None and not getattr(args, "init_checkpoint", None):
        raise SystemExit("--reset-action-std needs --init-checkpoint")
    if args.step_stop_iter < 0 or not 0.0 < args.step_stop_ratio < 1.0:
        raise SystemExit("--step-stop-iter >= 0 and 0 < --step-stop-ratio < 1")
    if not 0.0 <= args.fall_stop_share < 1.0:
        raise SystemExit("--fall-stop-share is a share in [0, 1)")
    if getattr(args, "step_patience", 0) < 0 or getattr(args, "step_patience_warmup", 0) < 0:
        raise SystemExit("--step-patience and --step-patience-warmup are >= 0")
    if getattr(args, "step_min_delta", 0.01) < 0.0:
        raise SystemExit("--step-min-delta is >= 0")


def apply_small_step_options(env_cfg, args) -> dict | None:
    """Swap the tracking terms for the variant. stock: nothing changes, returns None."""
    check_small_step_args(args)
    v = args.track_variant
    if v == "stock":
        return None
    from mjlab.managers import RewardTermCfg
    assert getattr(env_cfg, "scale_rewards_by_dt", True)
    tau = float(args.track_avg_tau)
    rl, ra = env_cfg.rewards["track_linear_velocity"], env_cfg.rewards["track_angular_velocity"]
    kv = KERNEL_OF[v]
    env_cfg.rewards["track_linear_velocity"] = RewardTermCfg(
        func=small_track_lin, weight=rl.weight, params=dict(variant=kv, tau=tau, command_name="twist"))
    env_cfg.rewards["track_angular_velocity"] = RewardTermCfg(
        func=small_track_ang, weight=ra.weight, params=dict(variant=kv, tau=tau, command_name="twist"))
    rec = dict(variant=v, kernel=kv, tau_s=tau, weights=[rl.weight, ra.weight], decoupled_off_axis=True)
    if v in PROGRESS_VARIANTS:
        pw = float(getattr(args, "progress_weight", PROGRESS_WEIGHT))
        assert "small_progress" not in env_cfg.rewards
        env_cfg.rewards["small_progress"] = RewardTermCfg(func=small_progress, weight=pw,
                                                          params=dict(tau=tau, command_name="twist"))
        rec["progress"] = dict(weight=pw, overshoot_at=OVERSHOOT_AT, overshoot_cost=OVERSHOOT_COST)
    if v == "v4":
        at = env_cfg.rewards["air_time"]
        at.func = make_air_small(at.func)
        rec["air_time_small"] = dict(factor=AIR_SMALL_FACTOR, band=[SMALL_LO, SMALL_HI])
    env_cfg.__dict__["_small_step_record"] = rec
    return rec


def reset_action_std(policy, value: float) -> dict:
    """Set the loaded actor's action std (std_param or log_std_param) to value; returns before/after means."""
    sd = dict(policy.named_parameters())
    for name, p in sd.items():
        if name.endswith("std_param"):
            before = float(torch.exp(p).mean()) if "log_std" in name else float(p.mean())
            with torch.no_grad():
                p.fill_(float(torch.log(torch.tensor(value))) if "log_std" in name else value)
            return dict(param=name, before=round(before, 4), after=value)
    raise SystemExit("reset_action_std: no std parameter in the actor")


class StepMetrics:
    """Window statistics for the in-job stop: small_disp_ratio, small_lift_share, fall_share."""

    def __init__(self, env, sensor_name: str = "feet_ground_contact"):
        self.env, self.sensor_name = env, sensor_name
        self.reset()

    def reset(self):
        self.disp, self.cmd_dist, self.small_ticks, self.lift_ticks, self.falls, self.ends = 0.0, 0.0, 0, 0, 0, 0

    def tick(self, dones=None):
        env = self.env
        cmd = env.command_manager.get_command("twist")
        c_xy = torch.linalg.norm(cmd[:, :2], dim=-1)
        m = (c_xy > SMALL_LO) & (c_xy <= SMALL_HI)
        dt = float(env.step_dt)
        if m.any():
            v = env.scene["robot"].data.root_link_lin_vel_b[m, :2]
            u = cmd[m, :2] / c_xy[m].unsqueeze(-1)
            self.disp += float((v * u).sum()) * dt
            self.cmd_dist += float(c_xy[m].sum()) * dt
            self.small_ticks += int(m.sum())
            air = env.scene[self.sensor_name].data.current_air_time
            if air is not None:
                self.lift_ticks += int((air[m] > 0).any(dim=-1).sum())
        if dones is not None:
            d = dones.bool()
            self.ends += int(d.sum())
            try:
                self.falls += int((env.termination_manager.get_term("fell_over") & d).sum())
            except (KeyError, ValueError):
                pass

    def row(self) -> dict:
        nan = float("nan")
        return dict(small_disp_ratio=round(self.disp / self.cmd_dist, 4) if self.cmd_dist else nan,
                    small_lift_share=round(self.lift_ticks / self.small_ticks, 4) if self.small_ticks else nan,
                    fall_share=round(self.falls / self.ends, 4) if self.ends else nan)


def step_stop_reason(args, rel_iter: int, row: dict) -> str | None:
    f = row.get("fall_share")
    # The action-std reset makes early falls expected (bw-n2-pre: 0.60 at relative iteration 50 with std 0.5 -> 0.31),
    # so with a step-stop iteration set the fall stop is read from that iteration on.
    if (args.fall_stop_share and f == f and f is not None and f > args.fall_stop_share
            and rel_iter >= (args.step_stop_iter or 0)):
        return f"fall_share {f} > {args.fall_stop_share}"
    if args.step_stop_iter and rel_iter == args.step_stop_iter:
        r = row.get("small_disp_ratio")
        if r is None or r != r or r < args.step_stop_ratio:
            return f"small_disp_ratio {r} < {args.step_stop_ratio} at relative iteration {rel_iter} (no small steps)"
    return None


def step_plateau_decision(args, rows: list[dict]) -> dict | None:
    """--step-patience: rows are this run's metrics rows ({"iter", "small_disp_ratio", ...}, one per metric
    interval). None when off, else train_checks.plateau_decision's record (stop None / "plateau" / "diverged")."""
    if not getattr(args, "step_patience", 0):
        return None
    from mjlab_microduck import train_checks as tc
    blocks = [dict(r, it=int(r["iter"])) for r in rows if "iter" in r]
    blocks = [{k: (float("nan") if v is None else v) for k, v in b.items()} for b in blocks]
    m = tc.parse_metric(f"small_disp_ratio:max:{args.step_min_delta}:0.25")
    return tc.plateau_decision(blocks, [m], warmup=args.step_patience_warmup, patience=args.step_patience, smooth=1,
                               min_finite=1)
