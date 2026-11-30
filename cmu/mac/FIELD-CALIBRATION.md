# What changes when the duck moves to a new floor or room

Every fetch constant below depends on the floor, the room or the walking policy. When any of them changes (new floor, new
room, new walking file), these are re-measured at power-on by the robot itself, before the first fetch. Shawn places
the ball and watches; he does not run tests.

## 1. Floor-dependent motion (changes with carpet / tile / wood and with the walking file)

- **Forward speed per slot** (`~/duck-speed-prior.json` `fwd`, consumer `ball_fusion.py` prior, `approach.py` burst
  lengths). Carpet 2026-11-30: S3 0.13 m/s at vx 0.25; TB2 faster.
  Measure: 2 forward bursts of 1.5 s toward the ball, leg odometry and camera travel compared standing.
- **Back speed per slot** (`back`). Carpet 2026-11-30 TB2: -0.19 m/s at -0.4 (46.9 cm in 2.42 s). S3 on the earlier
  floor barely retreated (1 of 7). Measure: 2 back bursts of 1.0 s, same comparison.
- **Turn rate and drift per slot** (`turn`, `approach.py` VTH_SPIN, burst turn goals). Measure: one left and one right
  burst, IMU heading.
- **Coast after the command ends** (`coast_m`, `approach.py` POLICY_COAST_M). Measure: travel from command end to
  standstill in the bursts above (legs + IMU).
- **Leg odometry slip scale and the per-tick cut** (`leg_max_v`, `ball_fusion.LegOdometry`). Measure: legs against
  camera over the same bursts; carpet pile makes the feet slip differently from tile.
- **First-step delay** (time from command to first foot lift). Measure: same bursts, joint log.

## 2. Floor-dependent vision

- **Floor texture false detections** (YOLOE carpet tufts; `seepick.BALL_WIDTH_OK` 9-30 mm width gate). Measure: a
  10 s look at the empty floor before the ball goes down; any detection is a false one.
- **Ball colour under the room light** (orange hue range, exposure). Measure: the first standing sighting; hue and
  brightness logged.
- **Camera height above the floor** (carpet pile sinks the feet a few mm; ball range is computed from it). Measure: the
  ball's floor width at a known standing distance (12 mm ball) gives the scale.

## 3. Floor-dependent pickup

- **Ball sinks into the pile** (bite height, `seepick` bite place). Measure: the bite grid only if the first bites
  close on nothing.

## 4. Room-dependent robot health

- **IMU gaps under detector load** (`FAULTS.json` brain-loop-stall). Measure: 30 s standing with the detector and
  frame saving on; count `imu_stall` rows and loops over 40 ms.
- **Network** (Wi-Fi in that building, `CURRENT-STATE.json` `a7z_network`). Measure: ssh reachable before the duck
  is placed.
- **IMU trim on a sloped floor** (`stand_posture_asbuilt`). Measure: `duck_posture.py --live` standing.

## Next power-on, 2026-12-01 or later (Hunt Library carpet)

Code waiting to go on the robot (committed, not on the A7Z): aaace3f2 (0.75 s zero before a turn or step back after a
forward walk), ed8a2c00 (all 16 forward looks, far to near, before any turn; ball-shaped boxes kept at the toe),
cc8dabef (legs lead the position estimate). Diff each against the A7Z copy before copying: the A7Z files are older and
patched in place.

1. Brain pinning test, BRAIN-PRIORITY.md (2 min, Shawn does nothing). Pass: 0 `imu_stall`, under 1 % ticks over 40 ms
   with the detector and frames on. If the old launch shows no gaps, the load was not reproduced.
2. Policies: forward S3 at vx 0.25 (carpet 0.12-0.13 m/s; distance set by burst length), back TB2. First check that
   S3 steps at all (run e: 13 bursts, no steps; cause unknown). Try TB2 back at -0.2 three times (never tried on
   carpet; sim 0.145 m/s) and keep -0.4 with short bursts if -0.2 does not move.
3. Calibration bursts (section above): writes fwd, back, turn and coast_m to `~/duck-speed-prior.json`. The first back
   move checks leg against camera travel (g back 1: legs 6.6 cm over the camera).
4. Fetch. Watch: no turn before the 16 looks; no false ball box on a foot.

## Power-on routine (target under 3 minutes)

1. ssh up, brain started, posture read standing.
2. 30 s health: IMU gaps with the detector on.
3. 10 s empty-floor look: false detections.
4. Ball placed 50 cm ahead. Two forward bursts, two back bursts, one left and one right turn, each measured standing
   by camera and legs. The speeds, coast and leg scale are written to `~/duck-speed-prior.json` automatically.
5. Fetch.

While walking, the fusion keeps adapting the speed scale from leg odometry against the command every burst, so
a wrong first number is corrected within a burst instead of within an hour.
