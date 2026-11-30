"""Walk up to an orange object in front, steering toward it and turning in place when it is far to the side, stop with
it about 10 cm ahead, measure it.

Runs on the A7Z beside walk_wired.py (which owns the servos): reads the head camera from a7z_cam.py (the camera
daemon, shared memory; started here if not running and stopped again at the end), the robot state from walk_wired's log, and
writes walk_wired's control file. Final-goal step 2 (walk to it), D-019; the crouch and grip stay in pickup.py.

Walking uses vx 0.25 with vtheta within +-0.3 (the app's arc rate; walk_brain holds it with the IMU against the
robot's left drift, trim in ~/.duck_yaw_trim.json), proportional to the bearing (K_TURN). Turning in place is vx 0,
vtheta +-0.3 (VTH_SPIN; walk_brain applies no straight-walk trim there, SPIN_TURN_MAX): used when the object is more than
FACE_START to the side at the start, or closer than FACE_NEAR_R and more than FACE_NEAR to the side (Shawn,
2026-10-24: get close as fast as possible, turning in place allowed). The first robot run (2026-10-24,
approach_1024-215636) also used turning in place, vtheta 0.6 and head yaw while walking, none of them robot-tested:
with the drift's trim (-1.1) the turn command sat at walk_brain's limit -2.0, the head looked right (-1.0 rad) and the
robot turned left toward the table edge while the command said right. The as-built sim with the drift (yaw torque
0.020 N m, trim -1.108) shows the same: turning right in place turns left (+120 deg in 6 s), a right arc at vtheta -0.6
with head yaw -1.0 turns -22 deg instead of -95; head pitch 0.5-0.65 with head yaw 0 leaves the arcs unchanged
(-96 / +105 deg in 6 s at vtheta -+0.3).
The sim's IMU must carry the robot's 4 deg sensor pitch that walk_brain.IMU_PITCH_TRIM undoes (brain_sim_check.py
--imu-pitch 4, approach_sim.py does): with it the drift that needs the robot's trim on a straight walk is 0.015 N m and
the first robot run (right arc -0.6, head yaw -1.0) turns left +39 deg in 6 s at 0.020; at 0.020 a right arc at -0.3
turns -65 deg with the head straight and -47 with the head 0.15 toward the turn; at 0.023 it turns left.
So: while walking the head only pitches to follow the object (HEAD_PITCH_WALK, yaw 0; default pose for the first
HEAD_FREE_S) and the body does the turning; an object behind the robot is not searched for; every turn (arc or in
place) is checked against the IMU heading (a turn the robot does not follow, or a turn the wrong way, stops the run); stale
walk_wired state (servo reads missing, IMU not fresh) keeps the robot standing or stops it.
Tracking is closed-loop: every frame is projected with the joints and gravity logged at its capture time (duck_kin.py)
and folded into the estimate, between frames the IMU heading change and the walking speed carry it, so a moved object
is followed (a jump of more than JUMP_M needs two agreeing frames). Where the object leaves the picture decides what
follows (Shawn, 2026-10-24): out of the bottom (head pitch 1.1 sees the floor from 0.13 m) the walk goes on straight on
dead reckoning to STOP_R; out of a side, the robot arcs that way with the head turned that way until it is back in view
(at most SIDE_TURN_MAX, then it stops and looks). At STOP_R it stops (the stride coasts 4-5 cm), so the object ends about 10 cm ahead of the foot-frame origin (the beak tip is at
x 0.07, the toes at -0.045); standing, the head looks down and MEASURE_N detections give the position.
With --detector yoloe or yoloworld (a learned model alone; yoloe is the fetch's since 2026-11-28) the walk stops at YW_STOP_R (about 0.22 m standing), the head never
pitches below 0.9 (no lowest look: the model boxed the robot's own foot there, 2026-11-27), boxes at the feet are
rejected, and the result is the standing measurement at about 0.22 m for the pick stage to creep the rest.

The head camera is the U20CAM (D-023); duck_kin projects with u20cam_intrinsics.json and u20cam_mount.json. The run
refuses to start while the intrinsics are the datasheet default or the mount has no fit (cam_calib.py, CAMERA.md).

  ~/.venvs/duck-policy/bin/python approach.py [--pitch-offset D]       on the A7Z, walk_wired running
  ~/.venvs/duck-policy/bin/python approach.py --observe 10             detections and floor positions only, no motion
"""
import argparse
import collections
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pi"))

VX = 0.25            # walk61 steps only at 0.25 (as-built sim and robot)
V_REAL = 0.15        # m/s ground speed at vx 0.25 once stepping, robot 2026-10-24 (CURRENT-STATE walk_speed_vx025;
                     # the as-built sim walks 0.10-0.12, approach_sim.py sets SIM_V_REAL)
V_ONSET_S = 1.0      # the gait needs about a second to get going; the estimate assumes half speed meanwhile
VTH_ARC = 0.3        # rad/s: the largest arc command, the app's arc rate (robot-remote.js ARC_VTHETA)
K_TURN = 1.0         # vtheta = K_TURN x bearing within +-VTH_ARC (two-level +-0.3 arcs overshot left in the sim)
BEARING_DEAD = math.radians(2)
VTH_SPIN = 0.3       # rad/s turning in place (walk_brain: no straight-walk trim, SPIN_TURN_MAX). Was 0.5 (sim only):
#                      robot 2026-11-06 on carpet, the 7th in-place turn at 0.5 rolled the duck onto its side
# Every in-place turn on the robot 2026-11-06 (table and carpet) stopped 13-22 deg past straight ahead, more than
# FACE_NEAR, so the next check turned it back the other way: 6 turns in a row, then the fall. After a first turn the
# residual is left to the walking arcs (+-0.3, robot-tested): another turn needs FACE_REFACE, and after FACE_MAX_N turns
# only MAX_WALK_BEARING.
FACE_REFACE = math.radians(35)
FACE_MAX_N = 3
NOT_IN_VIEW = "no orange object in front"   # the head scan found nothing: seepick turns the body and scans again
LOST_AT_FEET = "lost at the feet"   # the default walk only: estimate within NEAR_BLIND_R and not in the lowest look at
#                                     the stop. The name is historical: standing, the camera sees the floor from behind the
#                                     toes (fact camera_floor_view_standing, CURRENT-STATE.json), and one look covers about
#                                     10 cm, so the ball lies outside that look's stretch. seepick answers it with its look
#                                     sweep, never a step back; with stop_near the walk hands over instead (NEAR_UNSEEN)
NEAR_UNSEEN = "stopped near, not seen at the stop"   # stop_near: arrived (ok) with no measurement; seepick aims and sweeps
FACE_START = math.radians(20)   # bearing beyond which a walk starts with a turn in place
FACE_NEAR, FACE_NEAR_R = math.radians(15), 0.35   # closer than FACE_NEAR_R and further off than FACE_NEAR: stop, turn
FACE_DONE = math.radians(6)
FACE_SPRING = math.radians(12)   # an in-place turn springs back when it stops. Robot 2026-11-01, 16 spins: right +5 to +31 deg
                                 # (median about +10), left -2 to -10. So the object is carried this far past straight ahead
FACE_MEAN_S = 0.5                # the bearing that ends a turn is averaged over this: the gait sways the body +-10 deg
FACE_MAX_TURN = math.radians(150)
FACE_MAX_S = 10.0
SLOT_SWITCH_S = 0.75  # s at zero before a turn/back after a forward walk: walk_brain WALKFWD_ZERO_S 0.6 plus a margin
FACE_REST_S = 1.0    # standing after a turn in place before walking: the in-place turn coasts (sim, 2026-10-24)
MAX_WALK_BEARING = math.radians(60)  # object further to the side while walking: stop and turn in place
STOP_R = 0.145       # m from the foot-frame origin: stop here; the stride coasts 4-5 cm further (object ~0.10 ahead)
# What decides where the default walk stops: the walking look. While walking the head pitch is capped at HEAD_PITCH_WALK
# (1.1) and the policy holds the neck at 0.2-0.4 whatever it is told, so the picture's bottom edge lies on the floor at
# x 0.127-0.14 (duck_kin, U20CAM): the ball leaves the walking picture's bottom edge at about 0.13-0.15 m, and STOP_R
# sits there. The
# 2026-11-27 stops left it at x 0.113-0.149 (mean about 0.13, so this policy coasts about 1.5 cm, not walk61's 4-5).
# stop_near (seepick --stop-near; Shawn 2026-11-28 "是不是不如索性停近一点 顶多挪两次", the full quote in seepick.py):
# within NEAR_WALK_R the walking look may go down to NEAR_HEAD_PITCH_WALK (the lowest look's command, which the servo
# reaches as about 1.3; seepick's creep walks with it on the robot, FINDINGS item 4), which puts the bottom edge at x
# 0.09-0.10, so the ball's centre stays in the picture to about x 0.10-0.11; the walk steers the ball to the target's y
# (the beak closes 2.7 cm left of the y it is given) and stops once the estimate is NEAR_COAST_M beyond the target x.
# NEAR_COAST_M is the record's estimate-at-stop minus rest (STOP_R 0.145 against rests 0.113-0.149, mean 0.131): it
# holds the stride's coast, the frame lag and the walk's 2 cm obj_radius (the ball's is 0.6-0.85 cm) together, so it
# only holds with the default obj_radius; its spread on that record is about +-1.8 cm.
# The nearest stop this supports: the stop sent with the ball at about x 0.10, resting near 0.087. One limit: a stop
# decided nearer than about 0.10 is decided on dead reckoning below the walking picture's bottom edge. Standing there is
# no such limit: the camera sees the floor from behind the toes (x -0.04) out to 0.25 m by head pitch, about 10 cm per
# look (fact camera_floor_view_standing in CURRENT-STATE.json). So with stop_near a ball the stop's look does not show
# is not "lost": the walk ends arrived without a measurement (NEAR_UNSEEN) and seepick's aim looks and sweeps.
# In the standing measure the target (x 0.087, y 0.025) lies in the own-foot zone (OWN_FOOT_X, OWN_FOOT_Y): the caller
# passes stand_accept (seepick.near_accept, the exception ahead of the live toe line) or the ball is dropped as a foot.
NEAR_COAST_M = 0.015
# Floor position of a detection box (Approach.project). POS_EDGE: the box's bottom edge meets the floor (z = 0) and the
# object's centre lies obj_radius further along the line from the trunk origin (pickup.project's rule). Near the feet the
# camera stands ahead of the ball (camera x about 0.115, ball x 0.07-0.13), so that push points the wrong way, and the
# detector's box is 4-7 px wider than a 12 mm ball (analysis-1128/camcheck_size.json), which moves the bottom edge.
# POS_CENTRE: the box centre's ray meets the plane at the object's centre height (z = obj_radius), no push; a symmetric
# box inflation leaves the centre in place. A box cut by the picture's bottom edge keeps POS_EDGE under either rule
# (its centre is not the object's). The default and its replay: analysis-1128/camcheck_replay.py.
POS_EDGE, POS_CENTRE = "edge", "centre"
POSITION_RULE = POS_EDGE
NEAR_HEAD_PITCH_WALK = 1.45
NEAR_WALK_R = 0.30
EDGE = 0.05          # a blob within this fraction of the picture edge touches it
BLIND_MAX_M = 0.25   # after the object left the bottom of the picture: at most this far straight on dead reckoning
SIDE_TURN_MAX = math.radians(60)  # after it left a side of the picture: arc that way at most this far, then look
DONE_R = (0.05, 0.20)            # measured range accepted as arrived; seepick's aim measures again standing and its
#                                  moves close the last centimetres (was 0.17: a second walk from 0.174 m overshot the
#                                  ball, 2026-10-30)
DONE_BEARING = math.radians(25)  # measured bearing accepted as arrived
MAX_APPROACHES = 4
PATH_SLACK = 0.30    # m walked (dead reckoning) beyond the first distance to the object: stop
HEAD_FREE_S = 1.0    # head at the default pose for this long after a walk starts (a head-down start does not step)
DEFAULT_HEAD = {"neck_pitch": 0.3497, "head_pitch": 0.3497, "head_yaw": 0.0, "head_roll": 0.0}  # STAND (walk_brain)
HEAD_YAW_WALK = 0.0  # rad: no head yaw while walking or before a walk. Sim with the drift at 0.020 N m, right arc,
                     # head pitch 1.0: head yaw 0 -> -65 deg in 6 s, -0.15 (toward the right) -47, +0.15 -73, +0.3 -82;
                     # looking toward the turn eats it, so the body turns and the head only pitches
HEAD_PITCH_WALK = (0.5, 1.1)  # head pitch range while walking (0.5 sees from 0.32 m, 1.1 from 0.13 m)
NEAR_START_PITCH = 0.65  # use the shallow walking pose when it still keeps the ball clear of the frame edge
AIM_PERIOD_S = 0.25  # head aim recomputed at most this often (A7Z CPU)
NEAR_HEAD = {"neck_pitch": -0.75, "head_pitch": 1.45, "head_yaw": 0.0}  # the lowest look the brain accepts (both at the
# walk_brain HEAD_RANGE clip, default 0.35 -+ 1.10). What it shows standing is the fact camera_floor_view_standing in
# CURRENT-STATE.json (robot 2026-11-28: the floor from behind the toes to short of the bite centre, the feet in the
# picture; readings and stretches there). The 2026-11-12 figure (reads head 1.27 / neck 0.04, picture from about 0.07)
# was taken with the neck up and does not describe the present robot; the policy follows neck_pitch only loosely.
NEAR_KEEP_R = 0.17   # m: an object found this near stays in the lowest look until it is measured (no head lift, no turn)
AIM_V = 0.55       # standing: aim the object at this fraction of the image height
# standing scan, head straight: pitch 0.5, pitch 0.9 and the lowest look (which shows the floor from behind the toes,
# camera_floor_view_standing; the further poses' near edges depend on the neck as read). Each shows about +-35 deg of floor
# (duck_kin projection), and seepick turns the body about 50 deg between scans, so neighbouring directions overlap
# 20 deg without head yaw. The head-yaw poses (+-0.6, four of seven) only looked again at the direction just scanned
# or ahead at the next one; without them a scan takes 3 x (SETTLE_S + SCAN_DWELL_S) = 6.6 s per direction (was 15.4 s).
# 2026-11-27 voice fetch (Shawn): it looked down at its own feet first on every call while the ball lay 1 m ahead in
# plain view; far first now, the lowest look last (a ball at the feet is still found, a few seconds later).
SCAN_FAR = tuple({"head_pitch": p, "head_yaw": 0.0} for p in (0.5, 0.9))
# F16 (FETCH-PROBLEMS.json, 2026-11-28 e2eb: "它的视野肯定掠过球了 但是它没看到"): the three looks above leave the floor
# between the lowest look's far edge (x 0.07) and the 0.9 look's near edge (x 0.13 to 0.16 as the neck reads) unseen,
# where a ball near the feet lies. Two looks with the neck down fill it, from far to near so the head only goes down.
# Their stretches on the robot, from the e2ec recording (e2ec-diag/a1.jsonl, a2.jsonl, neck command -0.75, standing):
# head 0.37 to 0.49 shows x 0.11-0.12 to 0.23-0.25, head 0.88 to 0.96 shows x 0.05 to 0.15, the lowest look x -0.04 to
# 0.07 (analysis-1128/search_cover_robot.json); a scan now takes 5 x (SETTLE_S + SCAN_DWELL_S) = 11 s per direction.
SCAN_NEAR_PITCH = (0.4, 0.9)   # rad head pitch with the neck at NEAR_HEAD's: the e2ec stretches above, 2-4 cm overlap
SCAN_NEAR = tuple({"neck_pitch": NEAR_HEAD["neck_pitch"], "head_pitch": p, "head_yaw": 0.0} for p in SCAN_NEAR_PITCH)
SCAN = SCAN_FAR + SCAN_NEAR + (dict(NEAR_HEAD),)
SCAN_DWELL_S = 1.0
SCAN_ROCK_MAX_S = 3.0   # s at most that one scan pose waits for a rocking body to calm down
# Every forward look runs before any turn (Shawn 2026-11-30: "你要转身之前把前方的视野都扫一遍 ... 远的地方看一看，近的地方
# 看一看。你说球就在眼前，还在那转身"). e2e_1130f (13:08, before the near looks): three 20 s scans of the far and mid looks
# only, the neck never commanded down, each ended "no orange object in front" and seepick turned the body (vtheta -0.3)
# while the ball lay at the left toe. Two ways the scan could still end with looks not taken: (1) a search entered again
# after the robot had walked or turned went on from the pose index of the earlier search (only the looks after it ran,
# on floor the robot had since moved over); a search after any move now starts at the first look. (2) a look-down pose
# that stand() held up on a rocking body (after a body turn) got counted after SCAN_ROCK_MAX_S with the head still up;
# its time now starts only once the pose has really gone out, waited for up to SCAN_LOW_MAX_S.
SCAN_LOW_MAX_S = 10.0
SCAN_HOLD_S = 4.0   # s more on a scan pose while the detector has an unruled candidate in the picture
LOST_S = 1.5         # no detection this long while walking: stop and look
NEAR_BLIND_R = 0.30  # m: with the estimate this near, the walk stops after NEAR_BLIND_S without a real sighting, whatever
NEAR_BLIND_S = 0.5   # the reason (blur, left the picture, a turn). Robot 2026-11-12 (seepick_1112i, recorded frames): the
#                      ball was last in the picture at 0.5 m; the robot turned in place twice on its estimate, "ready"
#                      stamped a sighting it did not have, and it walked 1.5 s at an estimate of 0.34 m with the camera
#                      on the cabinets. It trod on the ball. A walk near the object needs the object in the picture.
READY_SEE_S = 3.0    # s: standing before a walk, the head on the estimate: no real sighting in this time -> search
JUMP_M = 0.25        # a detection this far from the estimate needs a second one agreeing within JUMP_AGREE_M
JUMP_AGREE_M = 0.10
TURN_CHECK_S = 3.0   # a turn held this long must show at least TURN_MIN_RATE in its direction (fitted slope)
TURN_MIN_RATE = math.radians(3)
WRONG_WAY_RATE = math.radians(10)    # fitted over WRONG_WAY_S, against the command. A real reversal ran 20-29 deg/s; 26 robot
                                     # spins on 2026-11-01 reach +21.6 deg/s over 1 s (sway) but +7.3 over 1.5 s (wrongway_replay.py)
LINE_RATE = math.radians(20)         # fitted over WRONG_WAY_S, either way on a straight walk
WRONG_WAY_S = 1.5
FRAME_MAX_AGE_S = 0.6
STATE_MAX_AGE_S = 0.5
STALE_WALK_S = 0.3   # stale state this long while walking: stop
STALE_START_S = 8.0  # stale state this long before the first step: give up
CMD_PERIOD_S = 0.2
CMD_FOR_S = 0.6
SETTLE_S = 1.2       # after a stop, before measuring
# The look-down head pose (NEAR_HEAD, head pitch 1.4) waits for a body that has stopped rocking: |trunk gyro| under
# STILL_GYRO for STILL_S. Robot 2026-11-06: standing calm reads median 0.01-0.4 rad/s; 1 s after a turn in place it
# was still rocking (median 0.97, peak 3.07), the head went down at once (the "already at" path skipped the settle)
# and the duck fell forward (seepick-fall-20261106/).
STILL_GYRO, STILL_S = 0.5, 0.5
# Once the look-down pose has gone out on a calm body, the head's own swing shakes the trunk: robot 2026-11-28
# (seepick_q0r_dry_1128) lowering head pitch 0.5 -> 1.4 read 0.55-0.84 rad/s, one tick 1.01, over all 6933 ticks of the
# run nothing above 1.01. Counted against STILL_GYRO, that lifted the head again, the swing up rocked the trunk, and the
# head bobbed 20 times in 58 s. While the low pose is out, rocking counts only above HEAD_SWING_GYRO: above that 1.01
# swing, below the 1.4 rad/s first reading of the growing post-turn oscillation that rolled the duck over on 2026-11-11
# (FAULTS.json yaw-oscillation-after-yaw-disturbance; 2026-11-06 falls rocked 0.97-1.5, but those are refused at
# STILL_GYRO before the low pose is first sent).
HEAD_SWING_GYRO = 1.2
HEAD_SETTLE_RAD = 0.1
HEAD_STILL_RAD, HEAD_STILL_S = 0.02, 0.3   # a head that has stopped short of its goal (load, limits) still measures
MEASURE_N, MEASURE_S = 5, 3.0
ALPHA_WALK, ALPHA_STAND = 0.5, 0.8   # filter gain of a new detection
MIN_AREA = 60
# The waits above assume a sighting about every CAM_PERIOD_S (colour filter at camera rate). A detector that runs one
# slow learned pass at a time (ball_detect.LearnedDetect, YOLO-World alone; its .period is measured) gets each wait
# stretched to at least this many of its periods, and it moves in bursts. YOLO-World DR on the A7Z (2026-11-27, live
# frames, brain running, nice 19): 4.14 s a pass with 1 thread, 2.77 s with 2; 4 threads dropped the brain from 47 to
# 41 Hz (loop up to 37 ms, 18 new servo misses in 30 s), so 2. Walking on through a 2.8 s pass moves 0.4-0.7 m blind.
# Burst: on a sighting walk at most BURST_M (dead reckoning; at most BURST_MAX_S) or turn in place at most BURST_TURN
# (IMU), then stand ("ready") until a pass on a frame taken STOP_SETTLE_S after that stop places the object, and decide
# again. The arrival is measured only from frames taken standing.
CAM_PERIOD_S = 0.1
SLOW_PERIOD_S = 0.3   # a detector slower than this is "slow": the burst walk applies
LOST_PERIODS, NEAR_BLIND_PERIODS, READY_SEE_PERIODS, DWELL_PERIODS, MEASURE_PERIODS = 4, 2, 4, 2, 3
BURST_M = 0.25        # m walked (dead reckoning, V_REAL) per burst
BURST_MAX_S = 2.5     # s: a burst never lasts longer (0.25 m at 0.15 m/s after the half-speed onset is about 2 s)
BURST_TURN = math.radians(20)   # rad turned in place per burst (IMU)
BURST_START_S = 3.0  # s: a burst turn may take this long to start turning (TB walkers start turns slowly, 2026-11-30)
TURN_MOVED_RAD = math.radians(3)   # a turn has started once the IMU heading moved this much
STOP_SETTLE_S = 0.5   # s after a stop before a frame counts as taken standing
YOLOWORLD_MODEL = os.environ.get("YOLOWORLD_MODEL") or os.path.expanduser("~/rt/models/dr.onnx")   # David's DR export
YOLOWORLD_PROMPTS = ("orange ball",)
YOLOWORLD_MIN_AVAIL_MB = 450   # MB free before the model loads (it takes about 273 MB peak)
PASS_DIR = os.environ.get("APPROACH_PASS_DIR")   # set: every learned pass saves its frame there
YOLOWORLD_CONF = 0.25   # David's shared starting threshold; vision-yoloworld-20261127/RESULTS.md has the robot frames
# YOLOE-11s (learned_target.onnx, prompt "small orange ball") alone, the fetch's detector since 2026-11-28 (Shawn:
# "换回YOLOE"). On 442 blind-labelled robot frames (extensions/vision-detector-20261128/out/v0_score.json) it found
# 0.80 of the balls against YOLO-World DR's 0.41 at 0.25 (10-30 wood floor 0.71 vs 0.35; balls of 35 px or more 21 of
# 22 vs 7 of 22), 1.05 vs 0.35 false boxes per 100 empty frames, all of its false boxes on the duck's own feet; on the
# A7Z 0.74 s a pass with 2 threads (test_approach.py), so it runs in the same slow-detector mode as YOLO-World alone.
YOLOE_MODEL = None      # None: learned_target.MODEL ($LEARNED_TARGET_MODEL or runtime-overlay/models/learned_target.onnx)
YOLOE_PROMPTS = ("small orange ball",)
YOLOE_CONF = 0.10       # learned_target.CONF
YOLOE_PERIOD0 = 0.8     # s per pass assumed until the first pass is timed
LEARNED_ALONE = ("yoloworld", "yoloe")
# The feet: the duck's feet are yellow-green on top and salmon-orange underneath, and both learned models box them in
# the low looks (YOLO-World the left foot at 0.844 on 2026-11-27 16:37; YOLOE 5 boxes on the test set, 18-44 % foot
# green). None of YOLOE's 114 boxes on real balls held any foot green, so a learned box with at least this share of
# foot-green pixels (box grown by 4 px) is dropped before the threshold.
FOOT_GREEN_SHARE = 0.10
FOOT_GREEN_HSV = ((25, 80, 80), (45, 255, 255))
# The close-range end with YOLO-World alone. Robot 2026-11-27 16:37 (voice_fetch_1127-163750): it walked from 0.77 m in
# three bursts and stopped with the ball a few cm ahead of the toes; in the lowest look (NEAR_HEAD) dr.onnx missed the
# ball (40 px at about (390,100)) and boxed the duck's own left foot at (235,241,14,14), score 0.844, and the run ended
# "lost at the feet". The same model found the ball at 0.26-1 m (scores 0.96). So with YOLO-World the walk stops
# further out, and the arrival is measured standing at head pitch 0.9 (floor from about 0.17 m), never in the lowest
# look; the result is that standing measurement, and the pick stage creeps the rest blind.
YW_STOP_R = 0.26      # m: stop here; the stride coasts 4-5 cm (STOP_R), so the robot stands about 0.22 m from the ball
YW_DONE_R = (0.12, 0.28)   # measured range accepted as arrived (the 0.9 look sees the floor from about 0.17 m)
YW_HEAD_PITCH_MAX = 0.9    # head pitch ceiling with YOLO-World alone: standing, walking and in the scan
YW_MEASURE_HEAD = {"head_pitch": YW_HEAD_PITCH_MAX, "head_yaw": 0.0}
YW_MEASURE_HEAD_R = 0.40   # m: an estimate this near is measured in YW_MEASURE_HEAD (no aiming lower)
# The scan without the lowest look, and a far look first. Robot 2026-11-27 16:57 (voice_fetch_1127-165657): the ball lay
# straight ahead about 1.5-2 m out; pitch 0.5 shows floor only to about 1 m and all seven passes saw bare floor, while
# at pitch 0.2 dr.onnx boxed the ball (11 x 12 px) with score 0.976 on the A7Z (Shawn: "它抬头的时候能看到的呀").
YW_FAR_LOOK = {"head_pitch": 0.2, "head_yaw": 0.0}
YW_SCAN = (dict(YW_FAR_LOOK),) + tuple(p for p in SCAN_FAR if p["head_pitch"] <= YW_HEAD_PITCH_MAX)
# and the near floor to each side: robot 2026-11-27 17:21 (voice_fetch_1127-172144) the ball lay about 0.25 m off at
# bearing -30 deg after the previous stop and the straight-ahead scan ended "no orange object in front".
# Shawn 2026-11-30 12:4x: "先看前方远处 不要盯着脚下", "抬头": the scan looks far first, ahead and to both sides with the
# head up (pitch 0.2, where the ball 1 m ahead showed at 18 x 13 px and YOLOE scored 0.67 on the walking robot), and
# only then lower; the near side looks come last.
YW_SCAN = (dict(YW_FAR_LOOK),) + tuple({"head_pitch": YW_FAR_LOOK["head_pitch"], "head_yaw": yv} for yv in (-0.5, 0.5)) \
    + tuple(p for p in SCAN_FAR if p["head_pitch"] <= YW_HEAD_PITCH_MAX)
YW_SCAN += tuple({"head_pitch": YW_HEAD_PITCH_MAX, "head_yaw": yv} for yv in (-0.5, 0.5))
# Then the near floor down to the feet, ahead and to both sides (Shawn 2026-11-30 13:1x: "球就在左脚前 ... 现在近处有不看了"):
# the scan above ended at x 0.13-0.16 while the ball lay at the left toe; the neck-down looks and the lowest look
# (camera_floor_view_standing: no blind zone at the feet, the lowest look shows x -0.04 to 0.07) close it.
YW_SCAN += tuple(dict(p, head_yaw=yv) for p in SCAN_NEAR + (dict(NEAR_HEAD),) for yv in (0.0, 0.4, -0.4))
# Sight range with YOLO-World: MAX_SEE_R (1 m) was set for the colour filter, which took orange things 2.8-5.9 m away
# for the ball (2026-11-01). The learned "orange ball" class scored 0.976 on the real ball at about 1.5-2 m.
YW_MAX_SEE_R = 2.5   # m
# A far ball takes many 0.25 m bursts at about 6 s each (a 2.8 s pass, settle, look): a burst walks half the remaining
# distance to the stop, at least BURST_M and at most BURST_M_MAX.
BURST_M_MAX = 0.6
# The walking policy's own coast after the command ends, beyond what STOP_R / NEAR_COAST_M already hold (they were fitted on
# S3 and walk61): ~/duck-speed-prior.json "coast_m". TB2 a1 robot 2026-11-30: legs read 12 cm (e2e_1130d burst 1, 52 cm
# walked for a 25 cm burst) and 6-23 cm after other moves (exam logs median 9 cm); the burst and the stop end that early.
try:
    with open(os.path.expanduser("~/duck-speed-prior.json")) as _f:
        POLICY_COAST_M = float(json.load(_f).get("coast_m", 0.0))
except (OSError, ValueError):
    POLICY_COAST_M = 0.0
# YW_NEAR_COLOUR: standing at the stop, YOLO-World loses the near ball. Robot 2026-11-27 17:06 (voice_fetch_1127-170639):
# stood at about 0.25 m with the ball 40 px in the picture centre; dr.onnx scored 0.855, 0.364, none, none, 0.095 on still
# frames and the run ended "lost at the feet" (16:37 likewise, plus a box on the own foot). The colour filter measured
# the near ball on all four colour arrivals that day. So in settle and measure a frame without a YOLO-World box goes to
# the colour filter, gated to the last YOLO-World box's neighbourhood and the horizon and foot rules. YOLO-World still
# finds the ball and leads the walk. Decided by the agent (Shawn 2026-11-27: "这个你决定").
YW_COLOUR_GATE_PX = 100
# YW_LOOK_YAW: nothing seen at the stop. Robot 2026-11-27 17:18 (voice_fetch_1127-171749): the robot yawed as it stopped,
# the ball (x 0.22 y -0.13, bearing -30 deg) left the pitch-0.9 picture and the run ended "lost at the feet". Before
# giving up, measure again with the head turned toward the estimate, then the other way; in these looks the colour
# filter is gated by ground distance to the estimate (YW_LOOK_GATE_M) instead of the picture position.
YW_LOOK_YAW = 0.5    # rad
YW_LOOK_GATE_M = 0.15
# The feet in the low looks: a YOLO-World box whose ground point is nearer than YW_FOOT_CLEAR_X, or whose bottom edge is
# below the picture row of the line x = YW_FOOT_CLEAR_X (across |y| up to YW_FOOT_ROW_Y), is the robot's own foot. The
# 11-27 false box projects to about x 0.10 y 0.02 (outside OWN_FOOT_*); the ball beside it to about x 0.14.
# A box there that looks like the ball (ball_box: whole, round, 10-24 mm wide on the floor) is kept: the neck-down scan
# looks cover x -0.04 to 0.25 to find the ball at the toes (Shawn 2026-11-30 "球就在左脚前", "你说球就在眼前，还在那转身"),
# and dropping every learned box under x 0.12 threw away exactly that ball, so the scan ended empty and seepick turned.
# The 11-27 foot box is 4 mm wide on the floor (14 px at x 0.10) and is still dropped; YOLOE's own foot boxes also go at
# FOOT_GREEN_SHARE before the threshold.
YW_FOOT_CLEAR_X = 0.12
YW_FOOT_ROW_Y = (-0.10, 0.0, 0.10)


MAX_SEE_R = 1.0      # m

# --fusion (Approach fusion=True; Shawn 2026-11-28: "approach 那段也改成摄像头测距，IMU估算等等，用卡尔曼滤波什么的，整合
# 不同传感器", "走路指令和步速是完全不行的 ... 不能用这么计算距离"): the estimate between frames comes from ball_fusion.BallFusion
# (ball-fusion-20261128/DESIGN.md: IMU heading, fitted command speed, accelerometer still / stepping, leg kinematics,
# camera sightings stamped at capture with a Mahalanobis gate) in place of predict()'s V_REAL carry and look()'s
# JUMP_M / ALPHA blend; self.walked is the filter's own body path; a blind stretch below the walking picture also ends
# when the filter says stop and look. Off (the default) leaves every line of the dead-reckoning behaviour as it was.
FUSION_EXT_SD = 0.01   # m: sd given to a position the state machine sets itself (the standing measure's median)


def foot_row(kin, st, w, h):
    """Picture row of the floor line x = YW_FOOT_CLEAR_X (its highest point across YW_FOOT_ROW_Y): below it are the
    feet. None when that line is not in front of the camera."""
    vs = []
    for yy in YW_FOOT_ROW_Y:
        uv = kin.ground_to_pixel(YW_FOOT_CLEAR_X, yy, st["q"], st["gb"], w, h)
        if uv is not None:
            vs.append(float(uv[1]))
    return min(vs) if vs else None


def below_horizon(kin, st, w, h, foot_clear=False):
    """accept(x, y, bw, bh) for orange_target.detect: an object on the floor is lower than the camera, so all of it lies
    below the horizon; a blob reaching above it (shelves, walls, people) is something else. foot_clear (YOLO-World
    alone): also reject boxes at or below the feet (YW_FOOT_CLEAR_X)."""
    if st is None:
        return None
    v_feet = foot_row(kin, st, w, h) if foot_clear else None

    def accept(x, y, bw, bh):
        v = kin.horizon_v(x + bw / 2.0, st["q"], st["gb"], w, h)
        if not (v is None or y > v):
            return False
        ball_like = foot_clear and ball_box((x, y, bw, bh), box_floor_width(kin, (x, y, bw, bh), st, w, h), w, h)
        if v_feet is not None and y + bh >= v_feet and not ball_like:
            return False   # the box reaches the rows of the robot's own feet (YOLO-World boxed a foot, 2026-11-27)
        # a 12 mm ball is seen to about 0.6 m. Runs 12 and 13 took orange 2.8-5.9 m away for it and walked over the real ball toward it (robot 2026-11-01)
        p = kin.pixel_to_ground(x + bw / 2.0, y + bh, st["q"], st["gb"], w, h)
        if p is not None and p[0] < OWN_FOOT_X and OWN_FOOT_Y[0] < abs(p[1]) < OWN_FOOT_Y[1] and not ball_like:
            # the robot's own foot. With the learned detector a ball-shaped box here is the ball just ahead of a toe:
            # a ball centred at x 0.10 y 0.04 has its base edge at x 0.08 y 0.03, inside this zone ("球就在左脚前")
            return False
        if foot_clear and p is not None and p[0] < YW_FOOT_CLEAR_X and not ball_like:
            return False
        return p is None or math.hypot(*p) <= (YW_MAX_SEE_R if foot_clear else MAX_SEE_R)
    return accept


# The feet are yellow-green outside and orange inside; in the lowest look the camera sees them. Robot 2026-11-12
# (seepick_1112g): three "objects" measured at x 0.03-0.04 y 0.04-0.06, width 8 mm, were the left foot (toe front edge
# projects to x 0.055, the foot covers y 0.02-0.05, recorded frame of seepick_1112f); the robot stepped back from its
# own foot three times while the ball lay by the door. Between the feet (|y| under 0.015) stays a place a ball can be.
# 2026-11-27 voice fetch on S3 (bw-s3-wh2-skills): the right foot read as an object at x 0.07 y -0.06 and the run
# ended "lost at the feet" with the ball elsewhere; S3 stands with the feet further forward than walk61 did.
OWN_FOOT_X = 0.085
OWN_FOOT_Y = (0.015, 0.07)
# Under the body: behind the toe line and within the feet's width. look() used to drop every box behind x 0.03, which also
# dropped a confirmed ball lying beside the feet (F16, 2026-11-28). A ball beside them (|y| at least OWN_FOOT_Y[1]) is kept
# and handed on with its bearing (p_measure arrives with it at the feet; seepick steps back, then turns, TURN_CLEAR_X).
UNDER_BODY_X = 0.03     # m: the toe line, the old cut (toes at x 0.02 to 0.03 in the 2026-11-28 stance, FINDINGS item 3)
BESIDE_X_MIN = -0.045   # m: further back than the lowest look's bottom edge (-0.042, camera_floor_view_standing) is not floor
#                         the standing camera shows ahead or beside: still dropped
# The feet reach past |y| 0.07 behind the toes: in the e2ec lowest looks 20 colour/learned boxes on the outer edges of the
# feet projected to x -0.036 to 0.001, |y| 0.089 to 0.111 on both sides (analysis-1128/search_cover_check.json). None was
# ball-shaped (tall slivers, edge-cut or 2-73 mm wide), so a box beside the feet must look like the ball to be kept: the
# test of seepick.near_accept, copied here because seepick imports approach.
BESIDE_BALL_W_M = (0.010, 0.024)   # m: floor width of a ball box (seepick.BALL_W_M: 13 to 17 mm on the robot 2026-11-28)
BESIDE_ROUND = (0.75, 1.33)        # box width / height of a whole ball (seepick.near_accept)


def under_body(p):
    """A floor point (x, y) under the body or on the feet: behind the toe line and inside the feet's width, or behind
    BESIDE_X_MIN. A point beside the feet is not."""
    if p[0] >= UNDER_BODY_X:
        return False
    return abs(p[1]) < OWN_FOOT_Y[1] or p[0] < BESIDE_X_MIN


def beside_feet(p):
    """Behind the toe line, outside the feet's inner width: a ball, or the outer edge of a foot (ball_box decides)."""
    return p[0] < UNDER_BODY_X and not under_body(p)


def box_floor_width(kin, bbox, st, w, h):
    """Floor width (m) of a box's bottom edge with the joints of st; None when a corner is above the horizon."""
    x, y, bw, bh = bbox
    a = kin.pixel_to_ground(x, y + bh, st["q"], st["gb"], w, h)
    b = kin.pixel_to_ground(x + bw, y + bh, st["q"], st["gb"], w, h)
    return None if a is None or b is None else math.dist(a[:2], b[:2])


def ball_box(bbox, floor_w, w, h):
    """A box that is whole in the picture, round and as wide on the floor as the ball (seepick.near_accept's test)."""
    x, y, bw, bh = bbox
    whole = x > 2 and y > 2 and x + bw < w - 2 and y + bh < h - 2
    return (whole and bh > 0 and BESIDE_ROUND[0] <= bw / float(bh) <= BESIDE_ROUND[1]
            and floor_w is not None and BESIDE_BALL_W_M[0] <= floor_w <= BESIDE_BALL_W_M[1])


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def rotate(x, y, a):
    """(x, y) in a frame turned by a (rad, left positive) relative to the old one."""
    c, s = math.cos(a), math.sin(a)
    return c * x + s * y, -s * x + c * y


class Approach:
    """The controller; camera, state and commands are injected so it runs in the sim and on fakes as on the robot.

    latest_frame() -> (frame_bgr, t_capture, index) or None; state() -> newest state dict or None; state_at(t) -> the
    state logged nearest to t; send(cmd) writes the control file; detect(frame, accept) -> detection dict or None
    (orange_target; accept drops blobs that reach above the horizon).
    A state dict has t, mode, torque, gb, q (dict by joint), yaw (IMU heading, rad) and ok (servo reads and IMU fresh;
    missing = ok)."""

    def __init__(self, kin, latest_frame, state, state_at, send, detect, now=time.time, log=print, obj_radius=0.02,
                 near_colour=None, stop_near=None, stand_accept=None, fusion=False, position_rule=None):
        # position_rule: POS_EDGE or POS_CENTRE for project(); None reads POSITION_RULE at each call
        self.position_rule = position_rule
        # fusion: the between-frame estimate from ball_fusion (FUSION_EXT_SD block); False keeps the V_REAL carry
        self.bf = self.legs = self._fus_est = None
        if fusion:
            import ball_fusion
            self.bf = ball_fusion.BallFusion()
            if hasattr(kin, "place") and getattr(kin, "feet", None):   # the real DuckKin; fakes have no leg model
                self.legs = ball_fusion.LegOdometry(kin=kin)
        self.stop_near = stop_near      # (x, y) foot frame: the near stop (NEAR_COAST_M, NEAR_HEAD_PITCH_WALK); None: STOP_R
        self.stand_accept = stand_accept  # (kin, st, w, h) -> accept: the box rule for frames taken standing (None: below_horizon)
        self.near_colour = near_colour   # YOLO-World runs: colour detect(frame, accept) for the standing measure (YW_NEAR_COLOUR)
        self.last_yw_c = None            # picture centre of the last YOLO-World box
        self.look_yaws = None            # YW_LOOK_YAW: head yaws still to try at the stop (None: not started)
        self.look_yaw = None             # the head yaw of the look in progress
        self.kin, self.latest_frame, self.state_fn, self.state_at = kin, latest_frame, state, state_at
        self.send_fn, self.detect, self.now, self.log, self.obj_radius = send, detect, now, log, obj_radius
        self.phase, self.result, self.t_phase = "start", None, now()
        self.est = None            # (x, y) of the object in the current foot frame
        self.est_t, self.est_yaw, self.seen_t = None, None, None
        self.real_seen_t = None   # the last frame that showed the object (seen_t is also stamped by phase changes)
        self.seen_walked = 0.0     # self.walked at the last detection
        self.pending = None        # a far-off detection waiting for a second one
        self.last_idx, self.walk_t0, self.cmd, self.cmd_t = None, None, None, 0.0
        self.face_b0 = None
        self.spin_head = None      # head command held through a spin: the one in force when it began (a walk's or the
        #                            stand before it); None: no head was commanded (the default pose) and none is sent
        self.scan_i, self.approaches, self.meas = 0, 0, []
        self.scan_rock_s = 0.0     # how long the current scan pose has waited for the body to calm down
        self.scan_moved = False    # walked or turned since the scan's poses were last started from the first
        self.head = dict(DEFAULT_HEAD)
        self.head_sent = None      # the head stand() last sent (its wanted pose, or that pose held up on a rocking body)
        self.turn = 0              # arc in force: -1 right, 0 straight, +1 left
        self.turn_t0 = None
        self.face_yaw0 = None      # IMU yaw when a turn in place began
        self.face_move_t0 = None   # when that turn had really started (TURN_MOVED_RAD turned)
        self.rest_until = 0.0      # p_ready stands until then
        self.rock_t = -1e9         # last time the trunk gyro was over STILL_GYRO
        self.rock_hard_t = -1e9    # last time the trunk gyro was over HEAD_SWING_GYRO
        self.low_out = False       # stand() has sent a look-down pose on a calm body and it is still wanted
        self.faces = 0             # in-place turns started in this approach (FACE_REFACE, FACE_MAX_N)
        self.yaws = collections.deque(maxlen=200)   # (t, unwrapped yaw) while walking
        self.face_dir, self.face_bs = None, collections.deque()   # the turn in place: its direction, recent bearings
        self.head_qs = collections.deque()          # (t, neck/head pitch/yaw) for head_still
        self.walked, self.walk_budget = 0.0, None
        self.stale_t = None
        self.blind_from = None
        self.exit = None           # where the object left the picture: "bottom", "left", "right" or None
        self.exit_yaw = None
        self.exit_t = 0.0
        self.last_box = None
        self.seen_cap_t = None     # capture time of the frame of the newest sighting (pause-and-look of a slow detector)
        self.stop_t = 0.0          # when the robot last stood after moving (a slow detector's sightings must be newer)
        self.burst_w0 = self.burst_t0 = None   # self.walked and the time at the start of this burst
        self.face_burst = False    # the last "ready" came from a turn burst (it continues one turn, not a new one)
        self._t_cap = None         # capture time of the frame look() is handing the detector
        self.trace = []
        # YOLO-World alone (ball_detect.LearnedDetect: every box one pass late): the far stop, the 0.9 look and the
        # foot filter (YW_*); colour and colour+yoloworld keep the close stop and the lowest look
        self.yw = bool(getattr(detect, "late_always", False))
        self.scan = YW_SCAN if self.yw else SCAN
        self.stop_r = YW_STOP_R if self.yw else STOP_R
        self.done_r = YW_DONE_R if self.yw else DONE_R
        if self.yw:
            self.stop_near = None   # a learned detector alone never looks low (the own-foot boxes, YW_*)

    # --- detector timing ---------------------------------------------------------------------------------------
    def det_period(self):
        p = getattr(self.detect, "period", None)
        return max(CAM_PERIOD_S, float(p)) if p else CAM_PERIOD_S

    def slow(self):
        return self.det_period() > SLOW_PERIOD_S

    def wait(self, base, periods):
        """base (tuned at camera rate) or that many detector periods, whichever is longer."""
        return max(base, periods * self.det_period())

    def standing_frame(self, t_cap):
        """A frame taken with the robot standing since STOP_SETTLE_S (a slow detector decides only from these)."""
        return t_cap is not None and t_cap >= self.stop_t + STOP_SETTLE_S and self.walk_t0 is None

    # --- helpers -----------------------------------------------------------------------------------------------
    def enter(self, phase, why=""):
        self.log(f"[{self.now():.1f}] {self.phase} -> {phase}{': ' + why if why else ''}")
        self.phase, self.t_phase = phase, self.now()
        self.burst_w0 = self.burst_t0 = None
        if phase == "search" and self.scan_moved:
            # the robot walked or turned since the looks before: every forward look again, far to near (SCAN_LOW_MAX_S)
            self.scan_i, self.scan_rock_s, self.scan_moved = 0, 0.0, False
        if phase not in ("ready", "face"):
            self.face_burst = False

    def finish(self, ok, why, stop=True, **kw):
        """stop=False leaves the control file alone: a guard or a person put the brain in another mode, and writing walk
        back would hand a tilted robot to the policy again (2026-11-06 seepick: the walk written 0.12 s after a guard
        stand drove a 15 deg roll to a 5.72 rad action and the duck fell)."""
        self.result = dict(ok=ok, why=why, **kw)
        self.walk_t0 = None
        if stop:
            self.send({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0, "head": dict(self.head)}, force=True)
        self.enter("done" if ok else "failed", why)

    def send(self, cmd, force=False):
        now = self.now()
        changed = cmd != self.cmd and (now - self.cmd_t >= 0.1 or any((self.cmd or {}).get(k) != cmd.get(k)
                                                                         for k in ("mode", "vx", "vtheta")))
        if force or changed or now - self.cmd_t >= CMD_PERIOD_S:
            self.send_fn(cmd)
            self.cmd, self.cmd_t = cmd, now

    def walk(self, vx, vth, st=None):
        """Hold-to-walk. Near starts keep the pitch that just saw the ball until active pitch tracking takes over."""
        now = self.now()
        if vx > 0:
            self.fwd_t = now
        elif now - getattr(self, "fwd_t", -1e9) < SLOT_SWITCH_S:
            # a turn or step back straight after a forward walk: walk_brain moves from the forward slot (S3) to the
            # turn/back slot only after WALKFWD_ZERO_S at zero, so hold zero until then. Robot 2026-11-30 e2e_1130i:
            # the face turn came 0.04 s after the forward burst, ran on S3 and stumbled (gyro 2.3 rad/s, tilt 8.5 deg)
            self.send({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0, "for_s": CMD_FOR_S})
            return
        self.low_out = False   # the stop after a walk is checked at STILL_GYRO again
        if vx or vth:
            self.scan_moved = True
        if self.walk_t0 is None:
            self.walk_t0 = now
            self.yaws.clear()
            self.exit = None
        turn = 0 if abs(vth) < 0.1 else (1 if vth > 0 else -1)   # the direction the IMU check holds it to
        if turn != self.turn or self.turn_t0 is None:
            self.turn, self.turn_t0 = turn, now
        cmd = {"mode": "walk", "vx": vx, "vy": 0.0, "vtheta": round(vth, 3), "for_s": CMD_FOR_S}
        if not vx:
            # the head does not move during a spin. All three spin falls had it moving: run 8 ramp 1.33 to 0.45 as the spin began, run 10 drop of
            # 0.6 rad at 1.25 s, run 11 pitch 0.72 to 0.19 and neck bowed when the head command was dropped at a walk-to-spin change (robot 2026-11-01)
            if self.spin_head is not None:
                cmd["head"] = self.spin_head
        elif now - self.walk_t0 >= HEAD_FREE_S:
            if st is not None and self.est is not None and now - getattr(self, "aim_t", -1.0) >= AIM_PERIOD_S:
                self.head, self.aim_t = self.aim_head(st, *self.est, walking=True), now
            cmd["head"] = {k: self.head[k] for k in ("head_pitch", "head_yaw") if k in self.head}
        elif (self.stop_near is not None and self.est is not None and math.hypot(*self.est) <= NEAR_BLIND_R):
            # Ready already aimed and verified a real sighting here. Dropping that pitch would lift
            # the camera for longer than the near vision watchdog allows.
            cmd["head"] = {"head_pitch": self.head["head_pitch"], "head_yaw": HEAD_YAW_WALK}
        self.send(cmd)

    def stand(self, head):
        """Zero command: the first one after a walk always goes out at once (the rate limit never delays a stop)."""
        stop = self.walk_t0 is not None or bool((self.cmd or {}).get("vtheta") or (self.cmd or {}).get("vx"))
        if stop:
            self.stop_t = self.now()
        self.walk_t0, self.turn, self.turn_t0 = None, 0, None
        self.head = dict(head)
        sent = dict(self.head)
        up = dict(sent)
        for k in ("head_pitch", "neck_pitch"):
            if k in up:
                up[k] = min(up[k], DEFAULT_HEAD[k]) if k == "head_pitch" else DEFAULT_HEAD[k]
        low = up != sent
        if self.rocking():   # no look-down on a rocking body; the wanted pose goes out once it is calm (rocking())
            sent, self.low_out = up, False
        else:
            self.low_out = low
        self.head_sent = sent
        self.send({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0, "head": sent}, force=stop)

    def face_limit(self, base):
        """Bearing beyond which an in-place turn starts: base before the first turn, FACE_REFACE after it (the turn
        overshoots; the arcs take the rest), MAX_WALK_BEARING once FACE_MAX_N turns are used."""
        if self.faces >= FACE_MAX_N:
            return MAX_WALK_BEARING
        return base if self.faces == 0 else max(base, FACE_REFACE)

    def rocking(self):
        """Over STILL_GYRO within STILL_S; over HEAD_SWING_GYRO once the look-down pose is out on a calm body."""
        return self.now() - (self.rock_hard_t if self.low_out else self.rock_t) < STILL_S

    def head_arrived(self, st, head):
        # neck_pitch is not waited for: the walking policy ignores neck commands (the neck stays 0.2-0.4 on the robot)
        return all(abs(st["q"][k] - v) < HEAD_SETTLE_RAD for k, v in head.items() if k in st["q"] and k != "neck_pitch")

    def head_still(self, st):
        """The head joints moved less than HEAD_STILL_RAD over the last HEAD_STILL_S (the near pose stops short of
        its goal in the as-built sim, so head_arrived never holds there)."""
        q = [st["q"].get(k, 0.0) for k in ("neck_pitch", "head_pitch", "head_yaw")]
        self.head_qs.append((st["t"], q))
        while self.head_qs and self.head_qs[0][0] < st["t"] - 2 * HEAD_STILL_S:
            self.head_qs.popleft()
        win = [p for t, p in self.head_qs if t >= st["t"] - HEAD_STILL_S]
        if self.head_qs[0][0] > st["t"] - HEAD_STILL_S or len(win) < 3:
            return False
        return all(max(p[i] for p in win) - min(p[i] for p in win) < HEAD_STILL_RAD for i in range(3))

    def project(self, det, st, w, h):
        """Floor position (x, y, cut) of the object's centre by the position rule (POSITION_RULE): POS_EDGE, the
        blob's bottom edge meets the floor (z = 0) and the centre lies obj_radius further along the ground ray
        (pickup.project's rule); POS_CENTRE, the box centre's ray meets the plane z = obj_radius. cut: the box reaches
        the picture's bottom row (then POS_EDGE under either rule)."""
        x0, y0, bw, bh = det["bbox"]
        cut = y0 + bh >= h - 1
        if (self.position_rule or POSITION_RULE) == POS_CENTRE and not cut:
            xy = self.kin.pixel_to_ground(x0 + bw / 2.0, y0 + bh / 2.0, st["q"], st["gb"], w, h, z=self.obj_radius)
            return None if xy is None else (xy[0], xy[1], False)
        xy = self.kin.pixel_to_ground(det.get("base_cx", det["cx"]), y0 + bh, st["q"], st["gb"], w, h, z=0.0)
        if xy is None:
            return None
        r = math.hypot(*xy)
        if r < 1e-6:
            return None
        return xy[0] * (r + self.obj_radius) / r, xy[1] * (r + self.obj_radius) / r, cut

    def predict(self, st):
        """Carry the estimate to now: turned by the IMU heading change, moved back by the distance walked."""
        if self.bf is not None:
            self.fusion_predict(st)
            return
        dt = 0.0 if self.est_t is None else max(0.0, st["t"] - self.est_t)
        step = 0.0
        if self.walk_t0 is not None and self.cmd and self.cmd.get("vx"):   # turning in place moves it no closer
            step = V_REAL * (0.5 if self.now() - self.walk_t0 < V_ONSET_S else 1.0) * dt
            self.walked += step
        if self.est is None:
            self.est_t, self.est_yaw = st["t"], st["yaw"]
            return
        x, y = rotate(self.est[0], self.est[1], wrap(st["yaw"] - self.est_yaw))
        self.est, self.est_t, self.est_yaw = (x - step, y), st["t"], st["yaw"]

    # --- fusion (--fusion) ---------------------------------------------------------------------------------------
    def fusion_sync(self):
        """The state machine sets self.est itself (the standing measure's median, None to search again): hand that to
        the filter before it moves on. None drops the track (the next sighting seeds a new one)."""
        if self.est == self._fus_est:
            return
        if self.est is None:
            self.bf.clear()
        else:
            self.bf.reset(self.est, FUSION_EXT_SD)
        self._fus_est = self.est

    def fusion_read(self, st):
        e = self.bf.estimate(st["t"])   # None while there is no track
        if e is not None:
            self.est = (e[0], e[1])
        self.est_t, self.est_yaw = st["t"], st["yaw"]
        self._fus_est = self.est

    def fusion_predict(self, st):
        """One control tick into the filter with what the state row carries: IMU yaw, gyro, the command in force, the
        accelerometer and quaternion (only when the row has them: parse_state's acc, quat_raw) and the legs (only
        with the real kinematics). self.walked grows by the filter's own forward travel (its dead-reckoned body pose,
        the step projected on the heading, backward and sideways not counted, as the old carry counted only forward
        walking), never command time x V_REAL."""
        import ball_fusion
        self.fusion_sync()
        acc_h = None
        if st.get("acc") is not None and st.get("quat_raw") is not None:
            acc_h = ball_fusion.linear_accel_heading(st["acc"], st["quat_raw"], st["yaw"])
        odo = None
        if self.legs is not None:
            try:
                odo = self.legs.step(st["q"], st["gb"], st["yaw"])
            except (KeyError, TypeError, ValueError, IndexError):
                odo = None   # a row without the full joint set: no leg reading this tick
        p0 = self.bf.pose[:2].copy()
        self.bf.predict(st["t"], st["yaw"], gyro=st.get("gyro"), cmd=st.get("cmd", self.cmd),
                        acc_h=acc_h, odo_dxy=odo)
        d = self.bf.pose[:2] - p0
        psi = float(self.bf.pose[2])
        self.walked += max(0.0, float(d[0] * math.cos(psi) + d[1] * math.sin(psi)))
        self.fusion_read(st)

    def head_rate(self, sc, t_seen):
        """|rad/s| of the head joints around a frame's capture (the camera's head-motion noise term)."""
        prev = self.state_at(t_seen - 0.1) if t_seen is not None else None
        if not prev or not sc or "q" not in prev or "q" not in sc:
            return 0.0
        dt = float(sc["t"]) - float(prev["t"])
        if dt < 0.02:
            return 0.0
        return max(abs(sc["q"].get(k, 0.0) - prev["q"].get(k, 0.0)) for k in ("head_pitch", "head_yaw")) / dt

    def fusion_look(self, det, p, sc, st, idx, w, h, t_cap):
        """A projected sighting into the filter, stamped at its frame's capture time; a gated one is traced with the
        filter's reason and moves nothing. Returns look()'s measurement dict or None."""
        t_seen = sc.get("t_cap")
        if t_seen is None:
            t_seen = t_cap
        g = sc.get("gyro")
        qual = dict(cut=bool(p[2]), walking=self.walk_t0 is not None, head_rate=self.head_rate(sc, t_seen),
                    gyro=None if g is None else float(np.linalg.norm(g)))
        had_track = self.est is not None
        r = self.bf.update(t_seen, (p[0], p[1]), qual)
        z, _ = self.bf.to_now(t_seen, (p[0], p[1]))
        if z is None:
            x, y = rotate(p[0], p[1], wrap(st["yaw"] - sc["yaw"]))
        else:
            x, y = float(z[0]), float(z[1])
        if not r["accepted"]:
            self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, rejected=[x, y], cut=bool(p[2]),
                                   d2=r["d2"], why=r["why"], est=list(self.est) if self.est else None))
            return None
        self.fusion_read(st)
        self.pending = None
        self.seen_t = self.now()
        self.real_seen_t, self.seen_cap_t = self.seen_t, t_seen
        self.seen_walked = self.walked
        fus = dict(d2=None if r["d2"] is None else round(r["d2"], 2), why=r["why"])
        if p[2] and had_track:
            # cut at the picture's bottom: the filter weighs it with the cut range sd (SIGMA_CUT_R); walking it is not a
            # measurement, standing the fused position is (as the dead-reckoning branch)
            self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, cut=[x, y], est=list(self.est), fusion=fus))
            if self.walk_t0 is not None:
                return None
            return dict(x=self.est[0], y=self.est[1], cut=True, area=int(det["area"]), cx=det["cx"], cy=det["cy"],
                        frame=idx, lag=round(self.now() - t_cap, 3), t_cap=t_seen)
        self.last_box = tuple(det["bbox"]) + (w, h)
        m = dict(x=x, y=y, cut=bool(p[2]), area=int(det["area"]), cx=det["cx"], cy=det["cy"], frame=idx,
                 lag=round(self.now() - t_cap, 3), t_cap=t_seen)
        if det.get("source"):
            m["source"] = det["source"]
        self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, meas=m, est=list(self.est), fusion=fus))
        return m

    def detect_at(self, frame, sc, w, h, late_ok=True, accept=None):
        """Run the detector on a frame taken in state sc. A detector that works in the background (ball_detect) gets
        the state with the frame and hands it back with a box it found later; a plain function gets the frame only.
        accept: the caller's own box rule in place of below_horizon (seepick's aim at the feet)."""
        accept = accept or below_horizon(self.kin, sc, w, h, foot_clear=self.yw)
        if hasattr(self.detect, "pending"):
            # the ctx carries the frame's capture time and the distance walked by then, so a late box is aged and moved
            return self.detect(frame, accept, ctx=dict(sc, t_cap=self._t_cap, walked=self.walked), late_ok=late_ok)
        return self.detect(frame, accept)

    def colour_near(self, frame, sc, w, h):
        """Standing near the object with YOLO-World: the colour filter on this frame, only within YW_COLOUR_GATE_PX of
        the last YOLO-World box and with the same horizon and foot rules (YW_NEAR_COLOUR)."""
        acc = below_horizon(self.kin, sc, w, h, foot_clear=True)
        cx0, cy0 = self.last_yw_c if self.last_yw_c is not None else (None, None)
        est = self.est

        def gate(x, y, bw, bh):
            if self.look_yaw is not None:   # head turned: the picture position means nothing; gate on the floor
                if est is None:
                    return False
                q = self.kin.pixel_to_ground(x + bw / 2.0, y + bh, sc["q"], sc["gb"], w, h)
                if q is None or math.hypot(q[0] - est[0], q[1] - est[1]) > YW_LOOK_GATE_M:
                    return False
            elif cx0 is None or math.hypot(x + bw / 2.0 - cx0, y + bh / 2.0 - cy0) > YW_COLOUR_GATE_PX:
                return False
            return acc is None or acc(x, y, bw, bh)
        det = self.near_colour(frame, gate)
        if det is not None:
            det = dict(det, source="colour")
            self.last_yw_c = (det["cx"], det["cy"])
        return det

    def look(self, st):
        """New camera frame -> detection projected with the state at its capture time, folded into the estimate."""
        fr = self.latest_frame()
        if fr is None:
            return None
        frame, t_cap, idx = fr
        if idx == self.last_idx or self.now() - t_cap > FRAME_MAX_AGE_S:
            return None
        self.last_idx = idx
        sc = self.state_at(t_cap) or st
        h, w = frame.shape[:2]
        self._t_cap = t_cap
        # a slow detector's every box is one pass late: it is taken while walking too, moved by the walk since its frame
        late_ok = self.walk_t0 is None or getattr(self.detect, "late_always", False)
        acc = self.stand_accept(self.kin, sc, w, h) if self.stand_accept is not None and self.walk_t0 is None else None
        det = self.detect_at(frame, sc, w, h, late_ok=late_ok, accept=acc)
        if det is not None and self.yw:
            self.last_yw_c = (det["cx"], det["cy"])
        elif det is None and self.near_colour is not None and (self.last_yw_c is not None or self.look_yaw is not None) \
                and self.walk_t0 is None \
                and self.phase in ("settle", "measure"):
            det = self.colour_near(frame, sc, w, h)
        if det is None:
            self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, det=None))
            return None
        sc = det.get("ctx") or sc   # a box the background detector found belongs to the state of its own frame
        p = self.project(det, sc, w, h)
        if p is None or p[0] < BESIDE_X_MIN:
            return None
        if p[0] < UNDER_BODY_X:
            # behind the toe line the duck's own orange parts project (the feet's pink bodies, their outer edges), so a
            # box there is kept only when it looks like the ball. Robot 2026-11-28 21:17: the ball lay between the toes
            # (x 0.022 y 0.013, a whole round 55 px box, 13 mm wide on the floor), every frame had it, and the old rule
            # (drop everything behind x 0.03) threw it away while the duck searched; Shawn: "它刚才好好地看着球 就在脚下
            # 你自己在那瞎找". The left foot in the same picture is a 170 x 151 px box 67 mm wide: still dropped.
            x0, y0, bw, bh = det["bbox"]
            a = self.kin.pixel_to_ground(x0, y0 + bh, sc["q"], sc["gb"], w, h)
            b = self.kin.pixel_to_ground(x0 + bw, y0 + bh, sc["q"], sc["gb"], w, h)
            if not ball_box(det["bbox"], None if a is None or b is None else math.dist(a, b), w, h):
                key = "beside_not_ball" if beside_feet(p) else "under_not_ball"
                self.trace.append({"t": self.now(), "phase": self.phase, "frame": idx, key: [p[0], p[1]]})
                return None
        if self.yw and p[0] < YW_FOOT_CLEAR_X and not ball_box(det["bbox"], box_floor_width(self.kin, det["bbox"], sc, w, h),
                                                               w, h):
            return None   # the feet (a background pass may return a box accept never saw); a ball-shaped box is the ball
        if self.bf is not None:
            return self.fusion_look(det, p, sc, st, idx, w, h, t_cap)
        x, y = rotate(p[0], p[1], wrap(st["yaw"] - sc["yaw"]))  # capture frame -> current heading
        x -= max(0.0, self.walked - sc.get("walked", self.walked))   # walked since that frame (dead reckoning)
        t_seen = sc.get("t_cap", t_cap)
        if p[2] and self.est is not None:
            # the blob reaches the picture's bottom: its base is below the bottom edge, so the projection is only an upper
            # bound on the range (robot 2026-10-24: cut blobs read 0.16-0.18 m while the robot walked onto the
            # object); the bearing is still good. Range = min(estimate, projection), bearing from this frame.
            r = min(math.hypot(*self.est), math.hypot(x, y))
            b = math.atan2(y, x)
            self.est, self.est_t, self.est_yaw = (r * math.cos(b), r * math.sin(b)), st["t"], st["yaw"]
            self.seen_t, self.seen_walked = self.now(), self.walked
            self.real_seen_t, self.seen_cap_t = self.seen_t, t_seen
            self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, cut=[x, y], est=list(self.est)))
            if self.walk_t0 is not None:
                return None
            # standing: still a measurement, the bounded range with this frame's bearing (the raw projection sent the
            # fake robot over a tall cut object, 2026-10-30); a tall object at 0.09 m stays cut in the near head pose
            # (as-built sim), so dropping these left the stop unmeasured
            return dict(x=self.est[0], y=self.est[1], cut=True, area=int(det["area"]), cx=det["cx"], cy=det["cy"],
                        frame=idx, lag=round(self.now() - t_cap, 3), t_cap=t_seen)
        fresh = self.est is None or self.now() - (self.seen_t or 0) > 2 * self.wait(LOST_S, LOST_PERIODS)
        if not fresh and math.hypot(x - self.est[0], y - self.est[1]) > JUMP_M:
            # far from the estimate: a moved object or a false blob; take it once a second frame agrees
            if self.pending is not None and math.hypot(x - self.pending[0], y - self.pending[1]) < JUMP_AGREE_M:
                fresh, self.pending = True, None
            else:
                self.pending = (x, y)
                self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, jump=[x, y], est=list(self.est)))
                return None
        else:
            self.pending = None
        if fresh:
            self.est = (x, y)
        else:
            a = ALPHA_WALK if self.walk_t0 is not None else ALPHA_STAND
            self.est = (self.est[0] + a * (x - self.est[0]), self.est[1] + a * (y - self.est[1]))
        self.est_t, self.est_yaw, self.seen_t = st["t"], st["yaw"], self.now()
        self.real_seen_t, self.seen_cap_t = self.seen_t, t_seen
        self.seen_walked = self.walked
        self.last_box = tuple(det["bbox"]) + (w, h)   # where it was in the picture, for where it leaves it
        m = dict(x=x, y=y, cut=bool(p[2]), area=int(det["area"]), cx=det["cx"], cy=det["cy"], frame=idx,
                 lag=round(self.now() - t_cap, 3), t_cap=t_seen)
        if det.get("source"):
            m["source"] = det["source"]
        self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, meas=m, est=list(self.est)))
        return m

    def aim_head(self, st, x, y, walking=False):
        """Head pitch that puts the object at AIM_V of the image height, head yaw toward it (within HEAD_YAW_WALK
        while walking; standing too, so a walk never starts with the head far round); the near pose when closer."""
        yaw = round(max(-HEAD_YAW_WALK, min(HEAD_YAW_WALK, math.atan2(y, x))), 3)
        lo, hi = HEAD_PITCH_WALK if walking else (0.35, NEAR_HEAD["head_pitch"])
        if walking and self.stop_near is not None and math.hypot(x, y) <= NEAR_WALK_R:
            hi = NEAR_HEAD_PITCH_WALK   # the near stop keeps the ball in the picture to about x 0.10
        if self.yw:
            hi = min(hi, YW_HEAD_PITCH_MAX)
        best, q = None, dict(st["q"], head_yaw=yaw, neck_pitch=DEFAULT_HEAD["neck_pitch"])
        H = self.kin.K.height
        for hp in np.arange(lo, hi + 1e-6, 0.05):
            q.update(head_pitch=float(hp))
            uv = self.kin.ground_to_pixel(x, y, q, st["gb"])
            if uv is None:
                continue
            err = abs(uv[1] - AIM_V * H)
            if best is None or err < best[0]:
                best = (err, float(hp))
        if walking:
            return {"head_pitch": round(best[1] if best else hi, 3), "head_yaw": yaw}
        if self.yw and (best is None or math.hypot(x, y) <= YW_MEASURE_HEAD_R):
            return dict(YW_MEASURE_HEAD, head_yaw=yaw)
        if best is None or (best[0] > 0.3 * H and math.hypot(x, y) < 0.2):
            return dict(NEAR_HEAD, head_yaw=yaw)
        return {"head_pitch": round(best[1], 3), "head_yaw": yaw}


    def turn_check(self, st, now):
        """The IMU must follow the arc: why the run stops, or None."""
        self.yaws.append((st["t"], st["yaw"] if not self.yaws else
                          self.yaws[-1][1] + wrap(st["yaw"] - self.yaws[-1][1])))

        def rate(span):
            """Fitted slope over the last span s: a gait in place sways +-10 deg, so two end points can cancel a turn
            (robot 2026-11-01: 43 deg gained in 2.2 s read as -1.2 deg/s)."""
            if self.yaws[0][0] > self.yaws[-1][0] - span:
                return None
            pts = [p for p in self.yaws if p[0] >= self.yaws[-1][0] - span]
            mt, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            den = sum((p[0] - mt) ** 2 for p in pts)
            return sum((p[0] - mt) * (p[1] - my) for p in pts) / den if den > 0 else None
        w = rate(WRONG_WAY_S)
        if w is not None and now - self.walk_t0 > HEAD_FREE_S:
            if self.turn and self.turn * w < -WRONG_WAY_RATE and now - self.turn_t0 > WRONG_WAY_S:
                return f"turning the wrong way: {math.degrees(w):+.0f} deg/s while the arc is {'left' if self.turn > 0 else 'right'}"
            if not self.turn and abs(w) > LINE_RATE and now - self.turn_t0 > WRONG_WAY_S:
                return f"not holding the line: {math.degrees(w):+.0f} deg/s on a straight walk"
        if self.turn and now - self.turn_t0 >= TURN_CHECK_S:
            w = rate(TURN_CHECK_S)
            if w is not None and self.turn * w < TURN_MIN_RATE:
                return (f"not following the {'left' if self.turn > 0 else 'right'} arc: {math.degrees(w):+.1f} deg/s "
                        f"over {TURN_CHECK_S} s")
        return None

    # --- the machine -------------------------------------------------------------------------------------------
    def step(self):
        st = self.state_fn()
        now = self.now()
        if st is None or now - st["t"] > STATE_MAX_AGE_S:
            if self.walk_t0 is not None:
                self.finish(False, "no fresh walk_wired state while walking")
            elif now - self.t_phase > 3.0 and self.phase not in ("done", "failed"):
                self.finish(False, "no fresh walk_wired state")
            return
        if self.phase in ("done", "failed"):
            return
        w = math.sqrt(sum(g * g for g in st["gyro"])) if st.get("gyro") is not None else 0.0
        if w > STILL_GYRO:
            self.rock_t = now
        if w > HEAD_SWING_GYRO:
            self.rock_hard_t = now
        if self.phase != "start" and st["mode"] != "walk":
            self.finish(False, f"walk_wired is in {st['mode']} mode (a guard, a head grip or a manual command)",
                        stop=False)
            return
        if not st.get("ok", True):    # servo reads missing or the IMU not fresh: the robot is blind
            self.stale_t = self.stale_t or now
            if self.walk_t0 is not None and now - self.stale_t > STALE_WALK_S:
                self.finish(False, f"walk_wired state stale for {now - self.stale_t:.1f} s while walking")
            elif self.walk_t0 is None and now - self.stale_t > STALE_START_S:
                self.finish(False, f"walk_wired state stale for {STALE_START_S:.0f} s (servo reads missing)")
            elif self.walk_t0 is None and self.phase != "start":
                self.stand(self.head)
            return
        self.stale_t = None
        self.predict(st)
        m = self.look(st)
        getattr(self, "p_" + self.phase)(st, now, m)

    def p_start(self, st, now, m):
        if st["torque"] and st["mode"] == "walk":
            self.enter("search")
            self.scan_i = 0
            return
        self.stand(dict(DEFAULT_HEAD))
        if now - self.t_phase > 6.0:
            self.finish(False, "walk_wired did not reach walk mode with torque on")

    def p_search(self, st, now, m):
        """Standing scan, no stepping; then the head back to straight ahead before any walk."""
        if self.est is not None and self.seen_t is not None and now - self.seen_t < 0.5:
            if not self.yw and self.est[0] > 0 and math.hypot(*self.est) <= NEAR_KEEP_R:
                # found at the feet with the head down: keep looking at it and measure. Robot 2026-11-12
                # (seepick_1112e): the scan saw the ball at x 0.08 y -0.02, "ready" lifted the head after 0.8 s to
                # turn in place 25 deg, and the ball was not in the picture when the head came down again (Shawn:
                # "一低头都能看到球了 还在找", "每次都是只快速低一下"). A neck-down scan look (SCAN_NEAR) that found it stays:
                # the lowest look ends at x 0.07 and would not show a ball the 0.9 look found at x 0.10 (F16)
                pose = self.scan[min(self.scan_i, len(self.scan) - 1)]
                self.head = dict(pose) if pose in SCAN_NEAR else dict(NEAR_HEAD)
                self.meas = []
                self.enter("settle", f"object at the feet x {self.est[0]:.2f} y {self.est[1]:.2f}: keep the head down, measure")
                self.t_phase -= SETTLE_S
                return
            self.enter("ready", f"object at x {self.est[0]:.2f} y {self.est[1]:.2f}")
            return
        self.stand(dict(self.scan[self.scan_i]))
        # stand() holds the head up on a rocking body (after a body turn): the pose's time starts once it is calm, or the
        # lowest look, first in the scan, would pass without a look down. Waited for at most SCAN_ROCK_MAX_S per pose:
        # a calm stand reads gyro up to 0.4 rad/s against the 0.5 limit, so "rocking" can come back at any time.
        held_up = self.head_sent != self.head   # a look-down pose stand() did not send yet (rocking body)
        if (self.rocking() and self.scan_rock_s < SCAN_ROCK_MAX_S) or (held_up and self.scan_rock_s < SCAN_LOW_MAX_S):
            self.scan_rock_s += now - self.t_phase
            self.t_phase = now
            if held_up and self.scan_rock_s >= SCAN_LOW_MAX_S:
                self.log(f"  scan look {self.scan_i + 1} of {len(self.scan)} still held up after {SCAN_LOW_MAX_S:.0f} s "
                         f"of rocking: looking with the head as it is")
            return
        dwell = self.wait(SCAN_DWELL_S, DWELL_PERIODS)   # a slow detector rules on at least two still frames
        if now - self.t_phase < SETTLE_S + dwell:
            return
        caps = getattr(self.detect, "done_caps", None)
        if self.slow() and caps is not None:
            # a slow detector rules on frames taken in THIS pose: DWELL_PERIODS finished passes whose frame was taken
            # SETTLE_S after the pose began. Robot 2026-11-27 16:53 (voice_fetch_1127-165325): the timer, still on the
            # 1 s first guess, left the head-up look after 3.2 s; its only pass used a frame from before the head
            # lifted, all three passes saw the floor at pitch 0.9 and the ball in front was never looked at (Shawn:
            # "它抬头的时候能看到的呀").
            n = sum(1 for c in caps if c is not None and c >= self.t_phase + SETTLE_S)
            if n < DWELL_PERIODS and now - self.t_phase < SETTLE_S + (DWELL_PERIODS + 2) * max(self.det_period(), 1.0) + 3.0:
                return
        # A candidate in the picture that the learned detector has not confirmed yet: stay on this pose until it has
        # ruled on still frames. Robot 2026-11-12 (seepick_1112m, Shawn watching): "最后一次转头已经看到球了，结果还是
        # 一样，完全不看": the scan left the pose on its timer while one learned pass takes a second.
        if getattr(self.detect, "pending", False) and now - self.t_phase < SETTLE_S + dwell + SCAN_HOLD_S:
            return
        self.scan_i += 1
        self.scan_rock_s = 0.0
        self.t_phase = now
        if self.scan_i >= len(self.scan):
            self.finish(False, NOT_IN_VIEW)

    def p_ready(self, st, now, m):
        """Standing, the head on the estimate with no head yaw (a walk never starts with the head round); the walk
        starts only once a frame shows the object there."""
        head = dict(DEFAULT_HEAD)
        if self.est is not None:
            head["head_pitch"] = self.aim_head(st, self.est[0], self.est[1], walking=True)["head_pitch"]
            if (self.stop_near is not None and math.hypot(*self.est) <= NEAR_BLIND_R
                    and head["head_pitch"] > NEAR_START_PITCH):
                start_q = dict(st["q"], head_pitch=NEAR_START_PITCH, head_yaw=HEAD_YAW_WALK)
                uv = self.kin.ground_to_pixel(*self.est, start_q, st["gb"])
                if uv is not None and 0 <= uv[0] < self.kin.K.width and 0 <= uv[1] < self.kin.K.height * (1 - EDGE):
                    head["head_pitch"] = NEAR_START_PITCH
        self.stand(head)
        if now < self.rest_until:
            return
        if self.head_arrived(st, head) or now - self.t_phase > 2.5:
            if self.est is None:
                self.enter("search", "lost while the head came back")
                return
            unseen = (not self.standing_frame(self.seen_cap_t)) if self.slow() else \
                now - (self.real_seen_t or 0) > self.wait(NEAR_BLIND_S, NEAR_BLIND_PERIODS)
            if unseen:
                if now - self.t_phase > self.wait(READY_SEE_S, READY_SEE_PERIODS):
                    if math.hypot(*self.est) <= NEAR_BLIND_R:
                        # robot 2026-11-30 12:54 (e2e_1130d): the first burst already passed the ball (Shawn); the
                        # estimate still put it near, a search then took something at 0.49 m, walked 40 cm and kicked
                        # the ball away. Near and unseen hands the estimate on (seepick aims and sweeps low there).
                        self.finish(False, LOST_AT_FEET, x=round(self.est[0], 3), y=round(self.est[1], 3))
                        return
                    self.est = None
                    self.enter("search", "not seen before the walk: look for it")
                return
            if self.walk_budget is None:
                self.walk_budget = math.hypot(*self.est) + PATH_SLACK
            self.seen_t = now
            b = math.atan2(self.est[1], self.est[0])
            near = math.hypot(*self.est) <= self.done_r[1]
            if near and (abs(b) <= DONE_BEARING or (not self.yw and self.est[0] > 0 and math.hypot(*self.est) <= NEAR_KEEP_R)):
                # the range p_measure accepts as arrived: measured from here, no walk and no turn. A walk coasts 4-5 cm
                # (the second walk from 0.174 m ran into the blind zone, 2026-10-30) and a turn in place this near moves
                # the feet over the ball
                self.enter("settle", f"already at x {self.est[0]:.2f} y {self.est[1]:.2f}: measure")
                self.t_phase -= SETTLE_S
                return
            if abs(b) > (FACE_DONE + FACE_SPRING if self.face_burst else self.face_limit(FACE_NEAR if near else FACE_START)):
                # a turn burst that has not reached the bearing goes on: the same turn, not a new one
                self.faces += 0 if self.face_burst else 1
                self.enter("face", f"bearing {math.degrees(b):+.0f} deg: turn in place first")
                self.face_yaw0, self.face_dir, self.face_move_t0 = st["yaw"], None, None
                # the turn carries the head command the robot stands with, so the head does not move as it starts (all
                # three spin falls of 2026-11-01 began with the head moving; walk_brain eases a missing head to default)
                self.spin_head = dict((self.cmd or {}).get("head") or head)
                return
            self.face_burst = False
            self.enter("approach", f"walk: estimate x {self.est[0]:.2f} y {self.est[1]:.2f}")

    def p_face(self, st, now, m):
        """Turn in place until the object is straight ahead, then stand and walk."""
        if self.walk_t0 is not None:
            why = self.turn_check(st, now)
            if why:
                self.finish(False, why)
                return
        if self.slow() and self.bf is None:
            # burst: turn at most BURST_TURN (or the bearing less the spring-back), stand, and let "ready" decide again
            # on a frame taken standing
            if self.face_dir is None:
                b = math.atan2(self.est[1], self.est[0]) if self.est is not None else 0.0
                self.face_dir, self.face_b0 = (1 if b > 0 else -1), b
            goal = min(max(abs(self.face_b0) - FACE_SPRING, FACE_DONE), BURST_TURN)
            # the burst's clock runs from the moment the trunk has really started turning (Shawn 2026-11-30: the TB
            # walkers start a turn slowly, so judge the turn by what it did, not by how long it was commanded);
            # before that, BURST_START_S at most
            turned_now = self.face_dir * wrap(st["yaw"] - self.face_yaw0)
            if self.face_move_t0 is None and abs(turned_now) >= TURN_MOVED_RAD:
                self.face_move_t0 = now
            timed_out = (now - self.t_phase > BURST_START_S if self.face_move_t0 is None
                         else now - self.face_move_t0 > BURST_MAX_S)
            if turned_now >= goal or timed_out:
                turned = math.degrees(wrap(st["yaw"] - self.face_yaw0))
                self.face_dir, self.face_b0, self.face_burst, self.face_move_t0 = None, None, True, None
                self.stand(self.head)
                self.rest_until = now + FACE_REST_S
                self.enter("ready", f"turn burst {turned:+.0f} deg: stand and look")
                return
            self.walk(0.0, self.face_dir * VTH_SPIN, st)
            return
        lost = self.est is None or now - (self.seen_t or 0) > self.wait(2.0, LOST_PERIODS)
        if lost and self.face_dir is not None and self.face_b0 is not None and abs(self.face_b0) > 0:
            # the default head does not see a near object: finish the bearing it had on the IMU
            if self.face_dir * wrap(st["yaw"] - self.face_yaw0) >= abs(self.face_b0) - FACE_SPRING or now - self.t_phase > FACE_MAX_S:
                self.face_dir, self.face_b0 = None, None
                self.stand(self.head)
                self.rest_until = now + FACE_REST_S
                self.enter("ready", "turned the bearing on the IMU")
                return
            self.walk(0.0, self.face_dir * VTH_SPIN, st)
            return
        if lost:
            self.enter("settle", "lost while turning in place: look")
            self.stand(self.head)
            return
        b = math.atan2(self.est[1], self.est[0])
        if self.face_dir is None:
            self.face_dir, self.face_b0 = (1 if b > 0 else -1), b
            self.face_bs.clear()
        self.face_bs.append((now, b))
        while now - self.face_bs[0][0] > FACE_MEAN_S:
            self.face_bs.popleft()
        mean = sum(p[1] for p in self.face_bs) / len(self.face_bs)
        if self.face_bs[-1][0] - self.face_bs[0][0] >= 0.8 * FACE_MEAN_S and self.face_dir * mean < FACE_DONE - FACE_SPRING:
            self.face_dir = None
            self.stand(self.head)
            self.rest_until = now + FACE_REST_S
            self.enter("ready", f"facing it (bearing {math.degrees(b):+.0f} deg)")
            return
        if abs(wrap(st["yaw"] - self.face_yaw0)) > FACE_MAX_TURN or now - self.t_phase > FACE_MAX_S:
            self.enter("settle", "turned in place too long: look")
            self.stand(self.head)
            return
        self.walk(0.0, self.face_dir * VTH_SPIN, st)

    def p_approach(self, st, now, m):
        x, y = self.est
        r, b = math.hypot(x, y), math.atan2(y, x)
        if self.walk_t0 is not None:
            why = self.turn_check(st, now)
            if why:
                self.finish(False, why, x=round(x, 3), y=round(y, 3))
                return
            if self.walked > self.walk_budget:
                self.finish(False, f"walked {self.walked:.2f} m, more than the {self.walk_budget:.2f} m budget",
                            x=round(x, 3), y=round(y, 3))
                return
        near_blind_s = self.wait(NEAR_BLIND_S, NEAR_BLIND_PERIODS)
        if r <= NEAR_BLIND_R and now - (self.real_seen_t or 0) > near_blind_s:
            self.enter("settle", f"not seen for {near_blind_s:.1f} s at r {r:.2f}: no blind walk near the object")
            self.stand(self.head)
            return
        if self.stop_near is not None:
            if x - NEAR_COAST_M - POLICY_COAST_M <= self.stop_near[0] and x > 0:
                self.enter("settle", f"estimate x {x:.3f} y {y:.3f}: near stop (the coast of about {NEAR_COAST_M * 100:.1f} "
                                     f"cm ends at x {self.stop_near[0]:.3f})")
                self.stand(self.head)
                return
            # the bearing that leaves the ball at the target's y, as seepick's align turn
            b = math.atan2(y, x) - math.atan2(self.stop_near[1], max(x, self.stop_near[0]))
        elif r - POLICY_COAST_M <= self.stop_r:
            self.enter("settle", f"estimate x {x:.2f} y {y:.2f} (r {r:.2f}): stop")
            self.stand(self.head)
            return
        if self.slow():
            if self.burst_w0 is None:
                self.burst_w0, self.burst_t0 = self.walked, now
                self.burst_len = min(BURST_M_MAX, max(BURST_M, 0.5 * (r - self.stop_r)))
            blen = getattr(self, "burst_len", BURST_M)
            if self.walked - self.burst_w0 >= max(0.05, blen - POLICY_COAST_M) \
                    or now - self.burst_t0 >= BURST_MAX_S * blen / BURST_M:
                self.log(f"  burst done: walked {self.walked - self.burst_w0:.2f} m, estimate r {r:.2f} "
                         f"b {math.degrees(b):+.0f} deg; stand and look (detector period {self.det_period():.1f} s)")
                self.stand(self.head)
                self.enter("ready", "burst done: look before the next one")
                return
        unseen = now - (self.seen_t or 0)
        gap = self.wait(0.3, 1.5)   # longer than this between sightings: it may have left the picture
        if unseen > gap and self.walk_t0 is not None and self.exit is None and self.last_box is not None:
            x0, y0, bw, bh, w, h = self.last_box
            self.exit = ("bottom" if y0 + bh >= h * (1 - EDGE) else "left" if x0 <= w * EDGE else
                         "right" if x0 + bw >= w * (1 - EDGE) else None)
            if self.exit:
                self.blind_from, self.exit_yaw, self.exit_t = self.walked, st["yaw"], now
                self.log(f"  left the picture at the {self.exit} (estimate r {r:.2f} b {math.degrees(b):+.0f} deg)")
        if unseen <= gap and (self.seen_t or 0) > self.exit_t:
            self.exit = None
        if self.exit == "bottom":    # below the walking picture: the last bit straight on dead reckoning
            if self.walked - self.blind_from > BLIND_MAX_M:
                self.enter("settle", f"walked {BLIND_MAX_M} m below the walking picture: stop and look")
                self.stand(self.head)
                return
            if self.bf is not None and self.bf.status(st["t"])["stop_and_look"]:
                s = self.bf.status(st["t"])
                self.enter("settle", f"fused estimate sd {s['sigma'] * 100:.1f} cm, {s['age']:.1f} s since a sighting, "
                                     f"below the walking picture: stop and look")
                self.stand(self.head)
                return
            self.walk(VX, 0.0, st)
            return
        if self.exit in ("left", "right"):   # out of a side: arc that way, head that way, until it is back
            side = 1 if self.exit == "left" else -1
            if abs(wrap(st["yaw"] - self.exit_yaw)) > SIDE_TURN_MAX:
                self.enter("settle", f"turned {math.degrees(SIDE_TURN_MAX):.0f} deg {self.exit} without finding it: look")
                self.stand(self.head)
                return
            self.head = dict(self.head, head_yaw=side * HEAD_YAW_WALK)
            self.aim_t = now           # keep this head yaw until it is seen again
            self.walk(VX, side * VTH_ARC, st)
            return
        lost_s = self.wait(LOST_S, LOST_PERIODS)
        if unseen > lost_s:
            self.enter("settle", f"not seen for {lost_s:.1f} s at r {r:.2f}: stop and look")
            self.stand(self.head)
            return
        # the near stop: no turn in place within the arrival range (a turn there moves the feet over the ball, and at
        # x 0.10 the bite's own y offset alone is 14 deg); the arcs and seepick's moves take the rest
        no_face = self.stop_near is not None and r < self.done_r[1]
        if (r < FACE_NEAR_R and abs(b) > self.face_limit(FACE_NEAR) and not no_face) or abs(b) > MAX_WALK_BEARING:
            self.faces += 1
            self.stand(self.head)
            self.face_yaw0, self.face_dir = st["yaw"], None
            self.spin_head = {k: self.head[k] for k in ("head_pitch", "head_yaw") if k in self.head} if self.walk_t0 is not None and now - self.walk_t0 >= HEAD_FREE_S else None
            self.enter("face", f"r {r:.2f} bearing {math.degrees(b):+.0f} deg: stop and turn in place")
            return
        vth = 0.0 if abs(b) < BEARING_DEAD else max(-VTH_ARC, min(VTH_ARC, K_TURN * b))
        self.walk(VX, vth, st)
        if m is not None:
            self.log(f"  seen x {m['x']:.2f} y {m['y']:.2f} -> est r {r:.2f} b {math.degrees(b):+.0f} deg, "
                     f"vtheta {vth:+.2f}, walked {self.walked:.2f} m")

    def p_settle(self, st, now, m):
        if now - self.t_phase < SETTLE_S or self.rocking():
            if self.rocking():
                self.stand(self.head)   # stand() holds the head up while the body rocks
            return
        if self.look_yaw is not None:
            self.head = dict(YW_MEASURE_HEAD, head_yaw=self.look_yaw)
        elif self.est is not None and self.head.get("neck_pitch") != NEAR_HEAD["neck_pitch"]:
            # the near pose chosen in p_measure ("not seen at the stop") stays; re-aiming here undid it every time and
            # the settle/measure pair looped for ever (test_object_beside..., 2026-10-30)
            self.head = self.aim_head(st, *self.est)
        self.stand(self.head)
        if self.head_arrived(st, self.head) or now - self.t_phase > SETTLE_S + 2.0:
            self.meas = []
            self.enter("measure")

    def p_measure(self, st, now, m):
        # the measuring pose is re-sent every tick: settle may have left the head held up (rocking), and nothing else
        # sends it here (robot 2026-11-28 seepick_q0r_dry_1128: a measurement ran with the head at the default pose)
        self.stand(self.head)
        still = self.head_still(st)
        if self.slow() and m is not None and not self.standing_frame(m.get("t_cap")):
            m = None   # a late box from a frame taken while moving: the arrival is measured standing only
        if m is not None and (self.head_arrived(st, self.head) or still):
            self.meas.append((m["x"], m["y"]))
        measure_s = self.wait(MEASURE_S, MEASURE_PERIODS)
        if len(self.meas) >= MEASURE_N or (now - self.t_phase > measure_s and self.meas):
            x, y = float(np.median([p[0] for p in self.meas])), float(np.median([p[1] for p in self.meas]))
            r, b = math.hypot(x, y), math.atan2(y, x)
            self.est, self.est_t, self.est_yaw = (x, y), st["t"], st["yaw"]
            self.log(f"  measured x {x:.3f} y {y:.3f} (r {r:.3f}, bearing {math.degrees(b):+.0f} deg) from {len(self.meas)}")
            self.look_yaws = self.look_yaw = None
            if self.done_r[0] <= r <= self.done_r[1] and (abs(b) <= DONE_BEARING or (not self.yw and x > 0 and r <= NEAR_KEEP_R)):
                # at the feet the bearing is large for a small side offset (3 cm at 7 cm is 23 deg) and a turn in
                # place moves the feet over the ball: the pick's own align step handles the side offset
                extra = dict(measured="standing", head_pitch=self.head.get("head_pitch"), detector=getattr(self.detect, "kind", "yoloworld")) \
                    if self.yw else {}
                self.finish(True, "arrived", x=round(x, 3), y=round(y, 3), r=round(r, 3),
                            bearing_deg=round(math.degrees(b), 1), approaches=self.approaches + 1, **extra)
                return
            if r < self.done_r[0] and self.stop_near is not None:
                # the near stop's whole point is a ball at the feet: seepick decides (its direct flow ends the try for a
                # ball nearer than the bite region, without a step back)
                self.finish(True, "arrived", x=round(x, 3), y=round(y, 3), r=round(r, 3),
                            bearing_deg=round(math.degrees(b), 1), approaches=self.approaches + 1)
                return
            if r < self.done_r[0]:
                self.finish(False, "too close (walk61 does not step back)", x=round(x, 3), y=round(y, 3))
                return
            self.approaches += 1
            if self.approaches >= MAX_APPROACHES:
                self.finish(False, f"not arrived after {MAX_APPROACHES} approaches", x=round(x, 3), y=round(y, 3))
                return
            self.enter("ready", "again")
            return
        if now - self.t_phase > measure_s:
            if self.stop_near is not None and self.est is not None and math.hypot(*self.est) < NEAR_BLIND_R:
                # the near stop and its look shows nothing: one look covers about 10 cm of floor and the ball lies
                # nearer or further (camera_floor_view_standing). Hand over to seepick's aim and its look sweep at the
                # walk's estimate; no "lost at the feet", no scan or turn from here
                self.finish(True, NEAR_UNSEEN, x=None, y=None, est_x=round(self.est[0], 3), est_y=round(self.est[1], 3))
                return
            if not self.yw and self.head.get("neck_pitch") != NEAR_HEAD["neck_pitch"] and self.est is not None and math.hypot(*self.est) < 0.3:
                self.head = dict(NEAR_HEAD)
                self.enter("settle", "not seen at the stop: near pose")
                self.t_phase = now - SETTLE_S
                return
            if self.yw and self.est is not None and math.hypot(*self.est) < YW_MEASURE_HEAD_R:
                if self.look_yaws is None:
                    sgn = -1.0 if self.est[1] < 0 else 1.0
                    self.look_yaws = [sgn * YW_LOOK_YAW, -sgn * YW_LOOK_YAW]
                if self.look_yaws:
                    self.look_yaw = self.look_yaws.pop(0)
                    self.head = dict(YW_MEASURE_HEAD, head_yaw=self.look_yaw)
                    self.enter("settle", f"not seen at the stop: look with head yaw {self.look_yaw:+.1f}")
                    return
            if self.est is not None and math.hypot(*self.est) < NEAR_BLIND_R:
                # near and not in the lowest look (default walk): no blind arrival and no scan from here (the scan's
                # nearest pose is this one); seepick answers with its look sweep. The head stays down.
                self.finish(False, LOST_AT_FEET, x=round(self.est[0], 3), y=round(self.est[1], 3))
                return
            self.est = None
            self.scan_i = 0
            self.enter("search", "not seen at the stop")


# --- the robot side (A7Z) ----------------------------------------------------------------------------------------
def camera_ready(kin, frame_w=None, frame_h=None):
    """None when duck_kin's camera is calibrated for the U20CAM the A7Z publishes, else why not and the command that
    fixes it (CAMERA.md, "U20CAM calibration")."""
    K, mount = kin.K, kin.mount
    run = "~/.venvs/duck-policy/bin/python cam_calib.py"
    if K.source == "datasheet":
        return f"the camera intrinsics are the datasheet default (u20cam_intrinsics.json): run `{run} --intrinsics` first"
    if frame_w and frame_h and abs(frame_w / frame_h - K.width / K.height) > 1e-3:
        return (f"the camera publishes {frame_w} x {frame_h} but the intrinsics are for {K.width} x {K.height}: "
                f"run `{run} --intrinsics` again")
    if mount is None or not mount.get("fit"):
        return f"the camera mount has no fit (u20cam_mount.json): run `{run} --mount` with the robot on stand61"
    fp = mount["fit"].get("intrinsics") or {}
    now = dict(model=K.model, fx=round(K.fx, 3), fy=round(K.fy, 3), cx=round(K.cx, 3), cy=round(K.cy, 3),
               dist=[round(d, 6) for d in K.dist])
    if any(fp.get(k) != v for k, v in now.items()):
        return (f"the mount was fitted with other intrinsics ({fp.get('date')}): refit it on the new ones, "
                f"`{run} --mount --from {mount['fit'].get('captures')}`")
    return None


class ShmCamera:
    """The head camera through a7z_cam.py, which keeps the camera open: the newest upright W x H BGR frame
    (a7z_cam.W x a7z_cam.H, 640 x 360 for the U20CAM) with its capture time and index. A daemon this run started is
    stopped by close() (the capture heats the closed head, a7z_cam.py); one that was already running stays.
    By default it refuses to open while duck_kin's U20CAM calibration is missing (camera_ready); callers that do not
    measure positions (the calibration itself, shoot.py's aiming, --observe) pass require_calibration=False."""

    def __init__(self, require_calibration=True):
        import a7z_cam
        self.w, self.h = a7z_cam.W, a7z_cam.H
        if require_calibration:
            from duck_kin import DuckKin
            why = camera_ready(DuckKin(), self.w, self.h)
            if why:
                sys.exit(f"not calibrated: {why}")
        self.dc = a7z_cam
        self.started = not a7z_cam.running()
        if not a7z_cam.ensure():
            if self.started:
                a7z_cam.stop()
            sys.exit("the head camera daemon (a7z_cam.py) has no fresh frame: see ~/duck-logs/a7z_cam.out")

    def latest(self):
        fr = self.dc.read_frame()
        if fr is None:
            return None
        return np.frombuffer(fr[0], np.uint8).reshape(self.h, self.w, 3), fr[1], fr[2]

    def close(self):
        if self.started:
            self.dc.stop()


class LogTail:
    """walk_wired's log read incrementally; the last two seconds of rows kept for the capture-time lookup."""

    def __init__(self, path, keep=100):
        self.f = open(path, "rb")
        self.f.seek(0, os.SEEK_END)
        self.buf, self.rows = b"", collections.deque(maxlen=keep)

    def poll(self):
        self.buf += self.f.read()
        *lines, self.buf = self.buf.split(b"\n")
        for ln in lines:
            try:
                self.rows.append(parse_state(json.loads(ln)))
            except (ValueError, KeyError, TypeError):
                continue

    def latest(self):
        self.poll()
        return self.rows[-1] if self.rows else None

    def at(self, t):
        return min(self.rows, key=lambda r: abs(r["t"] - t)) if self.rows else None


def parse_state(row):
    from walk_brain import NAMES, body_quat, yaw_of  # the log's q is in walk_brain.NAMES (servo ID) order
    # ok: the IMU sample valid and most servos read this tick (a single dropped read, ~4 % of ticks, is normal; the
    # first robot run had all 14 missing for 5.5 s after the walk switch, gyro frozen at 0)
    ok = bool(row.get("imu_valid", True)) and len(row.get("missing") or []) < len(NAMES) // 2
    s = dict(t=row["t"], mode=row["mode"], torque=row.get("torque"), gb=row["gb"], q=dict(zip(NAMES, row["q"])),
             gyro=row.get("gyro_body"),
             yaw=yaw_of(body_quat(row["quat"])) if row.get("quat") else 0.0, ok=ok)
    if row.get("acc") is not None and row.get("quat"):   # raw BNO085 accel and quaternion, for --fusion's still/stepping
        s.update(acc=row["acc"], quat_raw=row["quat"])
    if isinstance(row.get("cmd"), dict):
        s["cmd"] = row["cmd"]
    return s


def find_log():
    ps = subprocess.run(["pgrep", "-fa", "walk_wired.py"], capture_output=True, text=True).stdout
    for tok in ps.split():
        if tok.endswith(".jsonl"):
            return tok
    logs = sorted(glob.glob(os.path.expanduser("~/duck-logs/duck_wired_log_*.jsonl")), key=os.path.getmtime)
    return logs[-1] if logs else None


def send_file(path):
    def send(cmd):
        tmp = path + ".approach.tmp"
        with open(tmp, "w") as f:
            json.dump(cmd, f)
        os.replace(tmp, path)
    return send


def foot_green_share(f, bbox):
    """Share of yellow-green (foot) pixels in the box grown by 4 px."""
    import cv2
    import numpy as np
    x, y, w, h = (int(v) for v in bbox)
    roi = f[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    (h0, s0, v0), (h1, s1, v1) = FOOT_GREEN_HSV
    m = (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 1] >= s0) & (hsv[..., 2] >= v0)
    return float(np.count_nonzero(m)) / m.size


def make_detector(kind, lo, hi, model=None, conf=None, threads=2, period0=1.0, threaded=True):
    """colour -> orange_target.detect; yoloworld / yoloe -> ball_detect.LearnedDetect (the model alone);
    colour+yoloworld -> ball_detect.BallDetect. model and conf default to the kind's own. The model is loaded here, so
    a missing file fails before the robot moves."""
    import orange_target
    if kind == "colour":
        return lambda f, accept=None: orange_target.detect(f, lo, hi, MIN_AREA, accept=accept)  # noqa: E731
    import ball_detect
    import learned_target
    if kind == "yoloe":
        model, conf, prompts = model or YOLOE_MODEL or learned_target.MODEL, YOLOE_CONF if conf is None else conf, YOLOE_PROMPTS
    else:
        model, conf, prompts = model or YOLOWORLD_MODEL, YOLOWORLD_CONF if conf is None else conf, YOLOWORLD_PROMPTS
    try:   # the A7Z brain shares 2 GB; the YOLO-World session peaks at about 273 MB RSS (2026-11-27)
        avail = next(int(ln.split()[1]) for ln in open("/proc/meminfo") if ln.startswith("MemAvailable:")) / 1024
    except (OSError, StopIteration):
        avail = None
    if avail is not None and avail < YOLOWORLD_MIN_AVAIL_MB:
        raise SystemExit(f"MemAvailable {avail:.0f} MB < {YOLOWORLD_MIN_AVAIL_MB} MB: not loading {model}")
    m = learned_target.load(model, threads)
    missing = [p for p in prompts if p not in m.names]
    if missing:
        raise SystemExit(f"{model} has no class {missing} (it has {m.names})")

    passes = []   # one row per learned pass: raw candidates (score >= 0.05), the accepted box, the frame (PASS_DIR)

    def learned(f, accept=None):
        raw = learned_target.candidates(f, m, 0.05, prompts)
        feet = [c for c in raw if foot_green_share(f, c["bbox"]) >= FOOT_GREEN_SHARE]
        cands = [c for c in raw if c not in feet]
        hit = learned_target.detect(f, m, conf, accept=accept, prompts=prompts, cands=cands)
        row = dict(t=time.time(), hit=None if hit is None else [list(hit["bbox"]), round(hit["score"], 3)],
                   raw=[[list(c["bbox"]), round(c["score"], 3),
                         None if accept is None else bool(accept(*c["bbox"]))] for c in raw[:5]],
                   feet=[[list(c["bbox"]), round(c["score"], 3)] for c in feet[:5]])
        if PASS_DIR:
            try:
                import cv2
                os.makedirs(PASS_DIR, exist_ok=True)
                row["jpg"] = os.path.join(PASS_DIR, f"pass_{len(passes):03d}.jpg")
                cv2.imwrite(row["jpg"], f, [cv2.IMWRITE_JPEG_QUALITY, 80])
            except Exception as e:   # a failed save never stops the walk
                row["jpg_error"] = repr(e)
        passes.append(row)
        return hit
    learned.passes = passes
    learned.model, learned.conf = model, conf
    if kind in LEARNED_ALONE:
        d = ball_detect.LearnedDetect(learned, threaded=threaded, period0=period0)
        d.kind = kind
        return d
    if kind == "colour+yoloworld":
        return ball_detect.BallDetect(lo, hi, MIN_AREA, learned=learned, threaded=threaded)
    raise ValueError(kind)


def estimate_line(fusion):
    """The start line that says which between-frame estimate the run uses."""
    return ("estimate: ball_fusion EKF (--fusion: IMU heading, command speed, accelerometer, legs, gated camera)"
            if fusion else f"estimate: dead reckoning (V_REAL {V_REAL} m/s carry, JUMP_M gate)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", default="/tmp/duck_cmd.json")
    ap.add_argument("--log", default=None, help="walk_wired log (default: the --log of the running walk_wired)")
    ap.add_argument("--pitch-offset", type=float, default=0.0,
                    help="deg, extra nose-down on top of the fitted mount (tests only; cam_calib.py --mount fits the mount)")
    ap.add_argument("--hsv-lo", default="170,60,80")   # 2026-11-27 grey floor, U20CAM: the ball at 1 m read hue 0-6, sat 70-129
    ap.add_argument("--hsv-hi", default="22,255,255")
    ap.add_argument("--detector", choices=("colour", "colour+yoloworld", "yoloworld", "yoloe"),
                    default=os.environ.get("APPROACH_DETECTOR", "colour"),
                    help="colour: HSV filter at camera rate (default). yoloe: YOLOE-11s (learned_target.onnx) alone in a "
                         "background thread (the fetch's detector since 2026-11-28). yoloworld: David's YOLO-World alone, "
                         "the same way; waits scale to the measured period. colour+yoloworld: colour proposes, YOLO-World "
                         "confirms (ball_detect.BallDetect). $APPROACH_DETECTOR sets the default (voice_actor inherits it)")
    ap.add_argument("--yw-model", default=None, help="learned model (default: the detector's own)")
    ap.add_argument("--yw-conf", type=float, default=None, help="learned threshold (default: the detector's own)")
    ap.add_argument("--yw-threads", type=int, default=2)
    ap.add_argument("--yw-period0", type=float, default=None,
                    help="s per learned pass assumed until the first pass is timed (default 2.8 yoloworld, 0.8 yoloe)")
    ap.add_argument("--obj-radius", type=float, default=0.02)
    ap.add_argument("--observe", type=float, default=None, help="s; print detections only, no motion")
    ap.add_argument("--max-s", type=float, default=90.0)
    ap.add_argument("--fusion", action=argparse.BooleanOptionalAction, default=True,
                    help="estimate between frames from ball_fusion (IMU, command, accelerometer, legs, gated camera) "
                         "instead of the V_REAL dead reckoning")
    ap.add_argument("--trace", default=os.path.expanduser(f"~/duck-logs/approach_{time.strftime('%m%d-%H%M%S')}.jsonl"))
    args = ap.parse_args()
    import orange_target
    from duck_kin import DuckKin
    off = args.pitch_offset
    kin = DuckKin(pitch_offset_deg=off)
    import a7z_cam
    why = camera_ready(kin, a7z_cam.W, a7z_cam.H)
    if why and args.observe is None:
        sys.exit(f"not calibrated: {why}")
    log_path = args.log or find_log()
    if not log_path:
        sys.exit("no walk_wired log found: start the brain from the app first")
    lo, hi = (tuple(int(v) for v in a.split(",")) for a in (args.hsv_lo, args.hsv_hi))
    global PASS_DIR
    if PASS_DIR is None and args.trace:   # the learned passes' frames go beside the trace (about 30 kB each)
        PASS_DIR = os.path.splitext(args.trace)[0] + "_passes"
    period0 = args.yw_period0 if args.yw_period0 is not None else YOLOE_PERIOD0 if args.detector == "yoloe" else 2.8
    detect = make_detector(args.detector, lo, hi, args.yw_model, args.yw_conf, args.yw_threads, period0)
    learned_alone = args.detector in LEARNED_ALONE
    print(f"detector {args.detector}" + ("" if args.detector == "colour" else
                                         f" ({getattr(getattr(detect, 'learned', None), 'model', args.yw_model)}, conf "
                                         f"{getattr(getattr(detect, 'learned', None), 'conf', args.yw_conf)}, "
                                         f"{args.yw_threads} threads)"), flush=True)
    tail = LogTail(log_path)
    cam = ShmCamera(require_calibration=args.observe is None)
    print(f"log {log_path}, camera {kin.K.model} {kin.K.width}x{kin.K.height} ({kin.K.source}), mount "
          f"{(kin.mount or {}).get('source')}, extra pitch {off:+.2f} deg, arcs vtheta +-{VTH_ARC}, stop at r "
          f"{YW_STOP_R if learned_alone else STOP_R}",
          flush=True)
    if why:
        print(f"WARNING, positions are not trustworthy: {why}", flush=True)
    try:
        t0 = time.time()
        while cam.latest() is None and time.time() - t0 < 10:
            time.sleep(0.1)
        if cam.latest() is None:
            sys.exit("no camera frame in 10 s")
        if args.observe is not None:
            end = time.time() + args.observe
            while time.time() < end:
                fr, st = cam.latest(), tail.latest()
                s = tail.at(fr[1]) if fr else None
                fh, fw = fr[0].shape[:2] if fr else (cam.h, cam.w)
                det = detect(fr[0], below_horizon(kin, s, fw, fh, foot_clear=learned_alone)) if fr else None
                xy = None
                if det and s:
                    x0, y0, bw, bh = det["bbox"]
                    xy = kin.pixel_to_ground(det.get("base_cx", det["cx"]), y0 + bh, s["q"], s["gb"], fw, fh)
                head = {k: round(st["q"][k], 2) for k in ("neck_pitch", "head_pitch", "head_yaw")} if st else None
                print(f"{time.strftime('%H:%M:%S')} mode {st['mode'] if st else '-'} head {head} -> " +
                      (f"base x {xy[0]:.3f} y {xy[1]:.3f} m, {det['area']} px" if xy else
                       "no orange object" if not det else "seen, not on the floor ahead"), flush=True)
                time.sleep(0.5)
            return
        near_colour = None
        if learned_alone:
            import orange_target
            near_colour = lambda f, accept=None: orange_target.detect(f, lo, hi, MIN_AREA, accept=accept)  # noqa: E731
        print(estimate_line(args.fusion), flush=True)
        ctl = Approach(kin, cam.latest, tail.latest, tail.at, send_file(args.cmd), detect, obj_radius=args.obj_radius,
                       near_colour=near_colour, fusion=args.fusion,
                       log=lambda s: print(s, flush=True))
        end = time.time() + args.max_s
        while ctl.phase not in ("done", "failed"):
            if time.time() > end:
                ctl.finish(False, f"time limit {args.max_s} s")
                break
            ctl.step()
            time.sleep(0.05)
    except KeyboardInterrupt:
        send_file(args.cmd)({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0})
        print("interrupted: walk at zero command written (stand61)")
        ctl = None
    finally:
        cam.close()
        getattr(detect, "close", lambda: None)()
    if ctl is not None:
        os.makedirs(os.path.dirname(args.trace), exist_ok=True)
        with open(args.trace, "w") as f:
            for row in ctl.trace:
                f.write(json.dumps(row) + "\n")
            lp = getattr(getattr(detect, "learned", None), "passes", None)
            for row in lp or ():
                f.write(json.dumps({"learned_pass": row}) + "\n")
            f.write(json.dumps(dict(result=ctl.result)) + "\n")
        print(json.dumps(ctl.result))
        print(f"trace {args.trace}")


if __name__ == "__main__":
    main()
