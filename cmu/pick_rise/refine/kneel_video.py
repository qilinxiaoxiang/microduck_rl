"""The kneel in its own training env (the RC twin, e2e.py's walk DR and IMU), one episode per env: per-episode camera
visibility, head pitch at the hand-over, tilt and outcome, and mp4s of chosen episodes. The training-side half of the
robot-code gap study (robot_kneel_check.py / brain_sim_check.py --video are the runtime half).

    MUJOCO_GL=egl uv run --no-sync --with opencv-python-headless python cmu/pick_rise/refine/kneel_video.py \
        --kneel cmu/step/models/kneel_fa_s4_5796.onnx --num-envs 256 --videos 3 --out-dir ~/Downloads/kneel_gap
"""
import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "step"))
import e2e  # noqa: E402
import step_check as sc  # noqa: E402
from mjlab_microduck.tasks import cmu_ball_dock_env_cfg as bd  # noqa: E402
from mjlab_microduck.tasks import mdp as microduck_mdp  # noqa: E402

TASK = "Mjlab-KneelRise-DockFitC-Ball-RC-MicroDuck-CMU-Current"


def render(model, qpos, path, label, rows):
    import cv2
    data = mujoco.MjData(model)
    r = mujoco.Renderer(model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid, cam.distance, cam.azimuth, cam.elevation = model.body("robot/trunk_base").id, 0.55, 120.0, -18.0
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    for k in range(0, len(qpos), 2):
        data.qpos[:] = qpos[k]
        mujoco.mj_forward(model, data)
        r.update_scene(data, camera=cam)
        img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        t, tilt, seen = rows[k]
        put = lambda s, y, c=(255, 255, 255): cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)  # noqa: E731
        put(label, 22)
        put(f"t {t:5.2f} s  kneel  tilt {tilt:4.1f} deg", 46)
        put("camera: ball SEEN" if seen else "camera: ball not seen", 70, (80, 255, 80) if seen else (80, 80, 255))
        w.write(img)
    w.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--kneel", required=True)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--videos", type=int, default=3, help="episodes to render: held first, then misses, then falls")
    ap.add_argument("--label", default="training sim (RC)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-obs", default=None, help="npz of the actor obs (ticks x envs x 61), phase, held, ball rel")
    a = ap.parse_args()
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_env_cfg(a.task, play=False)
    e2e.apply_dr(cfg, "walk")
    e2e.apply_imu(cfg, "walk")
    cfg.scene.num_envs, cfg.seed = a.num_envs, a.seed
    cfg.events.pop("push_robot", None)
    cfg.curriculum.pop("dock_window", None)
    env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
    env.common_step_counter = 10 ** 7
    robot = env.scene["robot"]
    hp_j = robot.joint_names.index("head_pitch")
    pol = sc.Policy(a.kneel, a.device)
    n, T = a.num_envs, int(env.max_episode_length) - 1
    obs = env.reset()[0]["actor"]
    qpos, seen, tilt, rel, phase, obs_log, jaw = [], [], [], [], [], [], []
    jaw_j = next(i for i, nm in enumerate(robot.joint_names) if "jaw" in nm or "mouth" in nm)
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    hp0 = robot.data.joint_pos[:, hp_j].clone()
    vis0 = obs[:, 60].clone()
    twist = env.command_manager.get_term("twist")
    with torch.inference_mode():
        for _ in range(T):
            # the ball in the trunk frame (trunk xy, trunk yaw), as brain_sim_check's SpTrace obj_foot_xy reports it
            _, yaw = bd.foot_origin(env)
            e = env.scene["object"].data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
            rel.append(torch.stack([yaw.cos() * e[:, 0] + yaw.sin() * e[:, 1],
                                    -yaw.sin() * e[:, 0] + yaw.cos() * e[:, 1]], -1).cpu().numpy())
            phase.append(twist._gp_phase.clone().cpu().numpy())
            qpos.append(env.sim.data.qpos.clone().cpu().numpy())
            seen.append(obs[:, 60].cpu().numpy())
            obs_log.append(obs.cpu().numpy())
            jaw.append(robot.data.joint_pos[:, jaw_j].cpu().numpy())
            tilt.append(torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))).cpu().numpy())
            o, _, term, trunc, _ = env.step(pol(obs))
            obs = o["actor"]
            alive &= ~(term | trunc).bool()
            if not alive.any():
                break
        held = microduck_mdp.grasp_state(env, "object")["held"].cpu().numpy() & alive.cpu().numpy()
    seen, tilt, rel, phase = np.array(seen), np.array(tilt), np.array(rel), np.array(phase)
    i3 = np.minimum((phase < 0.3).sum(0), len(rel) - 1)          # first tick at phase 0.3, per env
    shift = rel[i3, np.arange(n)] - rel[0]                        # ball in the foot frame, hand-over -> phase 0.3 (m)
    early = seen[: int(0.3 * 4.0 / env.step_dt)]    # the first 0.3 of the 4 s pick phase: the descent
    fell = ~alive.cpu().numpy()
    summ = dict(task=a.task, kneel=a.kneel, n=n, held=round(float(held.mean()), 3), fell=round(float(fell.mean()), 3),
                handover_head_pitch_p10_50_90=[round(float(v), 3) for v in np.percentile(hp0.cpu().numpy(), [10, 50, 90])],
                visible_at_handover=round(float(vis0.mean()), 3),
                visible_frac_descent=round(float(early.mean()), 3),
                episodes_never_seen_in_descent=round(float((early.max(0) == 0).mean()), 3),
                max_tilt_p50_p90=[round(float(v), 1) for v in np.percentile(tilt.max(0), [50, 90])],
                ball_shift_to_phase03_cm_p50=[round(float(v) * 100, 2) for v in np.median(shift, 0)],
                ball_shift_to_phase03_abs_cm_p50_p90=[round(float(v) * 100, 2) for v in
                                                      np.percentile(np.linalg.norm(shift, axis=1), [50, 90])])
    print("KNEEL_TRAIN", json.dumps(summ))
    (out / "training_sim_summary.json").write_text(json.dumps(summ, indent=1))
    if a.save_obs:
        np.savez_compressed(a.save_obs, obs=np.array(obs_log), phase=phase, held=held, rel=rel, jaw=np.array(jaw))

    model = env.sim.mj_model
    picks = [("held", np.flatnonzero(held)), ("missed", np.flatnonzero(~held & ~fell)), ("fell", np.flatnonzero(fell))]
    k = 0
    for name, ids in picks:
        for i in ids[: max(1, a.videos // 3)]:
            path = out / f"training_sim_{name}_env{i}.mp4"
            rows = [(s * env.step_dt, float(tilt[s, i]), bool(seen[s, i])) for s in range(len(qpos))]
            render(model, [q[i] for q in qpos], path, f"{a.label}: {Path(a.kneel).stem} ({name})", rows)
            print("wrote", path)
            k += 1


if __name__ == "__main__":
    main()
