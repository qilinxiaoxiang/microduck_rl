# Three robot experiments: the walk, the pick-rise, then end to end (set up 2026-11-28)

They test the two retrains of 2026-11-28 one at a time, then together:

| | what | new policy | old one it replaces | why |
|---|---|---|---|---|
| **X1** | walk alone, three floors | round 8 slippery-floor walker (`cmu/step/queues/round8.sh`) | rcn030_w918 | rcn030 fell standing on the hard floor (11-26) and fell forward after stopping on wood; in sim it falls in 13-17 of 20 bursts at floor mu 0.2 |
| **X2** | kneel alone | the kneel retrained with the robot's jaw (`refine/queue_rj.sh`, arms rj / rjb) | fa_s4 @ 5796 | the robot's jaw is ~9x weaker than the training jaw: 0 of 34 held through the robot's code (`refine/JAW-RETRAIN-PLAN.md`) |
| **X3** | the pick-rise demo, end to end | X1's walker + X2's kneel | rcn030 + fa_s4 | the two together, as the demo runs |

Each one has a **sim gate first**, then robot blocks. `cmu/pick_rise/gates_20261128.sh WALK.onnx KNEEL.onnx` runs all
three sim gates. A policy whose gate fails stays held back in `cmu/step/arms.json`; **only Michael fills in
`waived_by`**. Agents do not edit `waived_by`, and do not install or arm anything on the robot.

**Ready to run (2026-11-29).** Sim gates all pass (Results). `arms.json`: kneel rj_s4_4496 (gate PASS), walkers
rcn030_w918 and rcs_l30_w918 waived by Michael. Session start, as `EXPERIMENT-pickrise.md` P0:

    git pull                                   # branch pick-and-rise
    cmu/step/step.sh check
    cmu/step/step.sh install                   # copies both walkers, the kneel, pickrise.py (KNEEL_X 7.85 cm)
    cmu/step/step.sh arm rcn030_w918           # or rcs_l30_w918; HOLD the duck. Switch arms between blocks the same way
    cmu/step/step.sh pick-check                # the arm, and that the brain loaded rj_s4_4496

rcs_l30's burst table is rcn030's (it has never walked on the robot); log its X1 bursts so `odom_report.py` can
replace it. The ball for kneel-alone runs goes **7.85 cm** ahead (no longer 9.5).

**Order:** X1 and X2 do not depend on each other; run either first. X3 only after both have passed on the robot.
Stop rules for every block are `RUNBOOK.md`'s: stop the session after one fall, two catches, any servo fault, or rocking
that does not settle. Someone spots every run. Every run starts from Balance stand, never Fixed stand.

## Which checkpoints

Chosen 2026-11-29 from the sim evals (Results below). Nothing new is installed.

| | run, checkpoint | file | sha | chosen because |
|---|---|---|---|---|
| X1 walker | round 8 `rcs_l30` @ 1499 (`walk_step_r8/2026-11-28_21-00-56_rcs_l30`) | `cmu/step/models/rcs_l30_w918.onnx` (= round8/rcs_l30_1499) | abe78d5565039e77 | the only round 8 run at most 2 of 20 falls in both mu 0.2 bursts (1 and 1; rcs_l45 1 and 4, rcs_w30 2 and 7, rcn030 8 and 12). Criteria: the fewest falls while walking and after stopping at mu 0.2 / 0.15, and no worse than rcn030 at mu 1.0 / 0.5 and under the servo-noise conditions |
| X2 kneel | kneel_rj `rj_s4` @ 4496 (`kneel_rj/2026-11-29_12-48-12_rj_s4`, resumed at 3500) | `cmu/step/models/kneel_rj_s4_4496.onnx` | f2e9425677f06cdf | passes at the moved window: 0.75 of 40 / 0.74 of 200, 0 falls (rj_s3 @ 2750, chosen first, held 0.39 at 9.45 cm and failed). Criteria: the most held in robot_kneel_check, among those that pass the gate |

## X1: the walk on three floors

**Sim gate** (`floor_eval.py` through the robot's brain, 20 seeds a case; `noise_eval.py`):
- bursts of 1.0 and 1.3 s at mu 0.2: at most 2 of 20 falls while walking or after stopping (rcn030: 13-17);
- at mu 1.0 and 0.5: no more falls than rcn030 (falls in the first 1 s Fixed stand are counted apart: they tip
  any walker);
- servo read noise 1-3 and the bare-floor case: no more falls than rcn030.

**Robot, per floor** (F1 the usual floor; F2 the hard floor where rcn030 fell standing; F3 Ryan's wooden floor). Alternate
the arms, rcn030 block then new block, on each floor:

| block | per arm | command | watch for |
|---|---|---|---|
| W1 stand | 1 x 30 s at zero command | Balance stand, hands off | creep, rocking, a fall while standing (F2) |
| W2 bursts | 3 x 1.0 s, 3 x 1.3 s | `step.sh single T`, then hands off **5 s after the stop** | distance, and the fall after the stop (F3) |
| W3 loop | 2 runs, ball 35-45 cm ahead | `step.sh run` | reaches the 18 cm stop without a catch |

About 11 runs per arm per floor; do F1 first and stop before F3 if F1 or F2 shows a fall for the new arm. Tape a start
line and 5 cm marks; film from the side at duck height. **Decision:** the new walker replaces rcn030 if it has no more
falls or catches than rcn030 on F1 and F2, fewer on F3, and its bursts still go forward.

## X2: the kneel alone

**Sim gate** (the lead's bar, `refine/robot_kneel_check.py`, 40 kneels through walk_wired / walk_brain / the jaw
controller, stand61 from the first tick): **at least 50 % held, under 5 % falls**. Also reported: e2e.py on the RJ
twin (training-side, the robot's jaw), so the two can be compared.

**K0 jaw bench check** (Shawn, about 10 min, duck on its stand, no floor runs; plan step 7). The robot-code sim's jaw
has never been checked against the real one:
1. Torque on, jaw at rest. Send "grip" and film the jaw from the side at 60 fps (or slow-mo): the time from the
   command to the jaw stopping, with nothing in it, and with the ball in it.
2. Ball in the closed jaw, held between the pads (not on the lips). Pull it out slowly along the beak with a string and
   a luggage scale (or a cup you fill with coins): the pull at which it slides. Three times. Then once with the ball
   only on the lips.
3. Write down the jaw's present current while gripping (the app's jaw readout, or `walk_wired` log line).

In sim (RJ twin, median of 512 kneels) the jaw is still +0.24 rad open at the "grip" command (phase 0.40) and shuts
about 0.16 s later (+0.03 rad at phase 0.44); it holds at most 0.055 N m, about 0.6 N at the pads (8.6 cm from the
pivot). If the real jaw is weaker or slower, the sim's jaw range moves down before X2 goes on.

**K1 kneel alone** (5 runs; `step.sh kneel`): ball placed by hand 7.85 cm in front of the toe line (`pickrise.KNEEL_X`),
centred. Expect: aim, kneel, bite, rise, 5 s holding, then the pose held. End a run with **Space** (holds the pose); never
Balance stand while it is bent over. **Decision:** good when it holds in at least 3 of 5 with no fall.

## X3: the demo end to end

**Sim gate:** X1 and X2 both passed in sim, and `robot_kneel_check.py --walk <X1 walker>` still passes X2's bar (the
walker fills stand61 under the kneel's start). e2e.py on the RJ twin with both policies is reported beside it.

**Robot** (after X1 and X2 passed on the robot; the walker is X1's winner, rcn030 if X1 keeps it. In the training
sim the full demo succeeds 0.56 with rcn030 and 0.41 with rcs_l30, whose walk-up refuses more often with the ball
36-41 deg to the side): `EXPERIMENT-pickrise.md`'s P1 (walk and aim, no kneel, 3 runs), then P3
(the demo, 5 runs, ball 30-45 cm ahead) with the new walker and kneel. First on F1, then on F3 if F1 goes well.
**Decision:** good when P3 holds the ball in at least 2 of 5 runs with no fall (as `EXPERIMENT-pickrise.md`).

## Score sheet (one row per run)

| exp | floor | block | arm | run | distance or ball start (cm) | bit | held at 5 s | fell | caught | notes |
|---|---|---|---|---|---|---|---|---|---|---|

Afterwards: `step.sh stop`, `step.sh upload --exp x20261128 score-sheet.md videos.txt`, `step.sh live` (HOLD the duck).

## Results

### Sim gates, 2026-11-29 (SIM ONLY)

Run on the CPU while the GPU was lent out (`cmu/pick_rise/cpu_gates_20261129.sh`; results in
`cmu/pick_rise/results/gates/rcs_l30_1499/` and `refine/results/robot_kneel*`). The GPU halves of the gates
(the kneel grid and e2e.py on the RJ twin for the X2 / X3 pair) are not run yet.

**X1, the walker: rcs_l30 @ 1499 passes, with one marginal case.** Falls while walking / after stopping, of 20
(each case also has 5 falls in the open-loop Fixed stand before the walk, for both walkers):

| floor mu | case | rcn030 | rcs_l30 @1499 |
|---|---|---|---|
| 1.0, 0.5 | stand, bursts 1.0 / 1.3 s | 0 | 0 |
| 0.2 | burst 1.0 s | 2 / 6 | 0 / 1 |
| 0.2 | burst 1.3 s | 2 / 10 | 1 / 0 |
| 0.15 | burst 1.0 s | 2 / 9 | 0 / 4 |
| 0.15 | burst 1.3 s | 4 / 7 | 0 / 5 |

Servo noise (noise_eval, 40 runs a condition): no falls at clean, SN1-3 for either; bare floor 0 against rcn030's 2;
worst_sn2 **25 against 24**, one more than rcn030 (both fail most runs in this stress case; within noise at n = 40,
but the gate's letter says "no more"). Costs: bursts are shorter, 1.0 / 1.3 s go 3.8 / 5.0 cm at mu 1.0 (rcn030 5.2 /
7.0) and 8 s walks 0.47 m (0.58); at mu 0.2 the upright bursts barely move (median 0.2 / -2.8 cm, rcn030 0.0 / 4.8).

**X2, the kneel: fails the bar.** robot_kneel_check (the robot's code, rcn030 in stand61, 0 falls everywhere):

| checkpoint | held, 40 draws | held, 200 draws |
|---|---|---|
| fa_s4 @ 5796 (the demo kneel) | 0.00 | |
| rj @ 1298 / 2250 | 0.20 / 0.325 | |
| **rj @ 2750** | 0.45 | **0.39** |
| rj @ 2997 (last) | 0.325 | 0.315 |
| rjb @ 1298 / 2000 | 0.05 / 0.25 | |
| rjb @ 2500 (last save; rjb stopped at 2700 on a NaN in the critic obs) | 0.40 | 0.35 |

Training side (kr_eval, RJ-RC twin, 512 kneels), rj @ 2997: held 0.50 (fa_s4 0.10); e2e.py with rcn030 0.54 success,
3.1 % falls (fa_s4 0.10). The bite reward (rjb) did not help.

**X3:** robot_kneel_check with rcs_l30 @ 1499 in stand61 and rj @ 2750: held 0.345 of 200, 0 falls (0.39 with
rcn030). Fails with X2.

### The gap is the ball distance (2026-11-29 evening, SIM ONLY)

rj extended 2997 -> 4496 (`refine/queue_rj_ext.sh`; rjb dropped). At the check's default ball spot (9.45 cm, =
`dockpick.DOCK_STOP`) it plateaued at 0.35-0.42 held of 200. The retrain moved the kneel's sweet spot closer; the
check and the dock never followed. robot_kneel_check, rj_s4 @ 4496, 200 draws, spread +-1 cm, 0 falls in every row:

| ball dx (cm) | 7.0 | **7.5** | 8.0 | 8.5 | 8.95 | 9.45 |
|---|---|---|---|---|---|---|
| held | 0.66 | **0.75** | 0.69 | 0.625 | 0.535 | 0.415 |

At 7.5 cm: rj @ 2750 0.51, @ 3250 0.61, @ 4496 0.75 (the extension helped); with rcs_l30 @ 1499 in stand61 (X3) 0.755;
spread +-2 cm 0.555. So X2's bar passes at 7.5 cm, **if the dock delivers the ball there**: the robot's dock stops at
`DOCK_STOP` 9.45 cm, where this kneel holds 0.415. Not yet checked: the dock run through to the kneel with the stop
moved (e2e through the robot code), and the kneel grid / e2e on the GPU for rj @ 4496 at the new spot.

**Which knob, and the window (2026-11-29, SIM ONLY).** The demo does not use the learned dock (`dockpick.DOCK_STOP`):
pickrise walks with steplook, then seepick's creeps bring the ball inside `pickrise.KNEEL_X` +- `KNEEL_WIN_X` (9.45
+- 1.2 cm, +- 1.5 sideways) and start the kneel. There is no robot-code sim of those creeps (brain_sim_check runs
only dockpick's runtime), so this folds the window into robot_kneel_check instead: rj_s4 @ 4496 with rcs_l30 @ 1499
in stand61, ball uniform over the window (both axes), 200 draws, 0 falls in every row:

| window | held |
|---|---|
| now: 9.45 +- 1.2 cm | 0.395 |
| 7.0-8.7 cm (centre 7.85 +- 0.85, sideways +- 0.85) | 0.74 |
| same centre, +- 1.5 cm both ways (window plus ~0.65 cm of camera error) | 0.655 |

The window can't be centred at 7.5 +- 1.2: the standing head's lowest look sees x 0.07-0.19 m (robot 2026-11-12),
so a ball under 7 cm is out of the picture and seepick steps back. Proposed: `KNEEL_X = 0.0785`,
`KNEEL_WIN_X = (-0.0085, 0.0085)`. Set in `pickrise.py` on Michael's OK (2026-11-29), not installed; next a P1 dry run on the robot (the "would pick at
dx .. cm" line against a ruler) to show the creeps can stop the ball in 7.0-8.7 cm.

### Full gates at the moved window (2026-11-29 night, SIM ONLY)

`gates_20261128.sh rcs_l30_1499 rj_s4_4496` (robot_kneel_check now defaults to KNEEL_X 7.85 cm), results in
`results/gates/rcs_l30_1499__rj_s4_4496/`:

| gate | result | verdict |
|---|---|---|
| X1 floors | mu 0.2 bursts 1 and 1 of 20 falls (rcn030 8, 12); mu 1.0 / 0.5 none | pass |
| X1 servo noise | clean / SN1-3 no falls for either; bare floor 0 (rcn030 2); worst_sn2 25 / 24 of 40, **124 / 132 of 200** | pass |
| X2 robot_kneel_check | 0.75 held of 40, 0 falls (rcn030 in stand61) | pass |
| X3 robot_kneel_check | 0.725 held of 40, 0 falls (rcs_l30 in stand61) | pass |
| X2 e2e.py (reported) | success 0.565, falls 4.8 %; held once handed over 0.77 | |
| X3 e2e.py (reported) | success **0.41**, falls 5.2 %; held once handed over 0.79 | |

X3's e2e drop is the walk-up, not the kneel: the step-look refuses 0.32 of runs (rcn030 0.16), mostly with the ball
36-41 deg to the side (rcs_l30 drifts sideways more), and its bursts are about 25 % shorter.

arms.json (2026-11-29): `kneel` is now rj_s4_4496 with gate PASS (fa_s4 recorded under `replaces`); rcs_l30_w918 is
added with rcn030's robot burst table. Both walkers (rcn030, rcs_l30) still FAIL the old deploy-gate diagnostic
(forward-lean tilt, distance against walk61) and need Michael's `waived_by` before step.sh will run either; until
then only walk61 is armed. Nothing installed.
