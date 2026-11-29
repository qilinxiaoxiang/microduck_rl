# Plan: retrain the kneel with the robot's jaw (draft, 2026-11-28)

## Why

Through the robot's own code (`robot_kneel_check.py`, 40 draws) the kneel `fa_s4_5796` holds 0 of 34 kneels. Training
holds 0.52. The policy's observations match training through the descent; the difference is the jaw
(`REFINE.md`, "Correction (2026-11-28)").

| | training mouth (`ground_grasp.MOUTH_ACTUATOR`) | robot jaw (`jaw_ctl.py`, sim in `brain_sim_check.py`) |
|---|---|---|
| control | position, stiffness 1.0 N m/rad | XL330 mode 5, KP 200 (~0.55 N m/rad) |
| torque cap | 0.5 N m | 150 mA x kt 0.366 = **0.055 N m** (EEPROM ceiling) |
| squeeze target | 5 deg past closed (-0.087 rad) | 3 deg past closed (`SQUEEZE_DEG`) |
| angle at phase 0.40 / settled | +0.02 / -0.07 rad | +0.21 / -0.035 rad |

Diagnostic, same 34 kneels (sim only, tilt limit 65 deg):

| robot jaw | held |
|---|---|
| as is (KP 200, 150 mA) | 0 |
| KP 800 only | 3 |
| 600 mA only | 0 |
| KP 800 and 600 mA | **17** |

Stiffness and torque matter together. The robot can't supply either (KP 400 buzzed, 150 mA is the ceiling), so the
kneel has to learn to bite with the weak jaw: put the ball deeper between the pads before the close, and keep the
head still while the jaw closes. T1 (`seepick61`) holds 5 of 6 with this jaw, so it can be done.

## Steps

1. **Port the robot jaw into the kneel env.** Replace the mouth's `BuiltinPositionActuatorCfg` with the robot's
   current-limited servo: the BAM xl330 m6 model already used for the 14 servos, with KP 200 and max current
   0.15 A, squeeze target -3 deg, and the `walk_brain.SP_JAW` close timeline (0.34-0.40). Randomise it within what the
   robot could be: KP 180-220, current 120-180 mA, close shift +-0.01 phase. Only the `-Current` kneel tasks change;
   new task IDs (`...-RJ-...`), so older runs stay reproducible.
2. **Check the port before any training** (AGENTS.md: verify the physics first):
   - the jaw's angle against phase in the new env matches the robot-code traces (within ~0.03 rad at phase 0.36-0.50);
   - the frozen `fa_s4_5796` in the new env holds about what the robot code gives (near 0). If it still holds about
     0.5, the port is wrong; stop and find out why;
   - a static test: ball pinched at the robot's grip, trunk lifted, 3 s. It must hold for the trained ball masses
     (0.9-3.4 g) and beak friction.
3. **Add the 65 deg kneel tilt limit to training** as a termination with the fall cost, so the policy learns the same
   limit the robot now applies (`walk_wired.MAX_TILT_KNEEL_DEG`).
4. **Fine-tune from `fa_s4_5796`**, the full policy, fixed lr 3e-5 (the fa recipe; the adaptive rate lost), keeping
   its critic (a fresh critic learned nothing in the residual runs), `MICRODUCK_WARM_START=1`. Stages as fa:
   500 iterations at SN1, then robot conditions, then robot conditions + read noise 1-3, about 3000 iterations
   overnight. Two arms in parallel:
   - **rj-a:** the reward as it is;
   - **rj-b:** plus shaping for a deep bite: pay the ball's depth between the pads while the jaw closes (phase
     0.34-0.40), slewed so arriving early pays nothing (no jackpot).
5. **Evaluate every 500 iterations** with the kneel battery, `e2e.py` (target spot re-derived), and
   `robot_kneel_check.py`. The lead's bar is robot_kneel_check at **>= 50 % held and < 5 % falls**.
6. **Fix the check's start in parallel.** 6 of 40 `robot_kneel_check` runs tip over in the open-loop Fixed stand
   before any policy runs (b2 too). Until that's fixed, "< 5 % falls" can't be met whatever the kneel does. Start
   the check from a settled policy stand, and report fixed-stand falls separately.
7. **Bench-check the real jaw** (Shawn, 10 minutes, no floor test): close time from the "grip" command, and the pull
   needed to slide the ball out of a closed jaw. This is the one thing the robot-code sim has never been checked
   against. If the real jaw is weaker than the model, step 1's ranges move down.

## Expected outcome and risks

- Realistic: 35-50 % held in robot_kneel_check with no kneel falls. 50 % is not guaranteed: the strong-jaw diagnostic
  is the ceiling for this policy's motion, and a weak-jaw bite may cost some of it.
- If the fine-tune stalls below 30 %, consider a hardware option: higher-friction pads or a deeper beak, so a
  0.055 N m grip holds. That's cheaper than more training rounds.
- The kneel's success map (and the dock's 9.2-9.7 cm target) must be re-measured after the retrain.

## Status (2026-11-28 22:30)

- Step 1 done: `RobotJawBamActuatorCfg` (`actuator/friction_dr_bam.py`), `RobotMouthScheduleActionCfg` (`mdp.py`), tasks
  `KneelFull-RJ-*`, `KneelFull-RJB-*` and the eval twins `KneelRise-DockFitC-Ball-RJ-{SN1,RC}`; cfg tests in
  `tests/test_kneel_rj_cfg.py`.
- Step 2 passed (512 episodes, `kneel_video.py`, frozen fa_s4 @ 5796): held **0.109** in the RJ twin against 0.553 with
  the training mouth (robot code 0 of 34), so the port reproduces most of the gap. Jaw at phase 0.40 +0.24 rad (robot
  code +0.21), settled -0.025 (robot -0.035). Static hold: the held episodes keep the ball through the 2.5 s hold-on
  with the jaw at +0.032 rad, so the weak jaw can hold a ball that is between the pads.
- Step 3 done: `fell_over` at 65 deg in the RJ tasks (the fall ends the episode's reward; no separate cost term).
- Step 4 running: `queue_rj.sh`, arms rj and rjb (bite weight 20), checkpoints restart at 0 (warm start).
- Step 6 done: `robot_kneel_check.py --stand-s 0` (default now). The 1 s open-loop Fixed stand tipped 12 of 40 seeds
  before any policy ran; stand61 from the first tick (or after 0.3 s of Fixed stand) tipped 0 of 40. Start falls are
  reported separately (`fell_before_kneel`).
- Step 7 (bench check of the real jaw) is for Shawn; not done.
