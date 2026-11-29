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

**Order:** X1 and X2 do not depend on each other; run either first. X3 only after both have passed on the robot.
Stop rules for every block are `RUNBOOK.md`'s: stop the session after one fall, two catches, any servo fault, or rocking
that does not settle. Someone spots every run. Every run starts from Balance stand, never Fixed stand.

## Which checkpoints

Filled in once the evals are in. Until then, both rows are empty and nothing new is installed.

| | run, checkpoint | file | sha | chosen because |
|---|---|---|---|---|
| X1 walker | | | | the fewest falls while walking and after stopping at mu 0.2 / 0.15, and no worse than rcn030 at mu 1.0 / 0.5 and under the servo-noise conditions |
| X2 kneel | | | | the most held in robot_kneel_check, among those that pass the gate |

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

**K1 kneel alone** (5 runs; `step.sh kneel`): ball placed by hand at the chosen kneel's dx in front of the toe line,
centred. Expect: aim, kneel, bite, rise, 5 s holding, then the pose held. End a run with **Space** (holds the pose); never
Balance stand while it is bent over. **Decision:** good when it holds in at least 3 of 5 with no fall.

## X3: the demo end to end

**Sim gate:** X1 and X2 both passed in sim, and `robot_kneel_check.py --walk <X1 walker>` still passes X2's bar (the
walker fills stand61 under the kneel's start). e2e.py on the RJ twin with both policies is reported beside it.

**Robot** (after X1 and X2 passed on the robot): `EXPERIMENT-pickrise.md`'s P1 (walk and aim, no kneel, 3 runs), then P3
(the demo, 5 runs, ball 30-45 cm ahead) with the new walker and kneel. First on F1, then on F3 if F1 goes well.
**Decision:** good when P3 holds the ball in at least 2 of 5 runs with no fall (as `EXPERIMENT-pickrise.md`).

## Score sheet (one row per run)

| exp | floor | block | arm | run | distance or ball start (cm) | bit | held at 5 s | fell | caught | notes |
|---|---|---|---|---|---|---|---|---|---|---|

Afterwards: `step.sh stop`, `step.sh upload --exp x20261128 score-sheet.md videos.txt`, `step.sh live` (HOLD the duck).

## Results

None yet.
