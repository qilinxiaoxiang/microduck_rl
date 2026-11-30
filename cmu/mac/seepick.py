"""Find an object of a named colour, walk to it, pick it up with the learned seeing pick, and retry when it fails or the
object slips out of the beak (final-goal steps 1-4, D-019; cmu/grasp/PLAN-seeing-pickup.md, the coordinator layer).

Runs on the A7Z beside walk_wired.py, like approach.py, whose controller it reuses for finding and walking. Phases:
  approach  approach.Approach with this colour's detector: scan, walk, stop with the object about 10 cm ahead
  aim       standing, head aimed at it, MEASURE_N detections -> object centre (foot frame) and width; an empty look
            starts the look sweep (sweep_looks: looks covering the floor from behind the toes to SWEEP_FAR_X, from the
            estimate outward); not found after the whole sweep: the try ends (never a step back on a ball not seen)
  align     inside the pick window around the trained spot (SPOT, +-PICK_WIN): pick; to the side: turn in place toward
            it; too far: a short walk burst; too close: step back (BACK_VX, at most BACK_BURSTS bursts a try, a new
            measurement after each), still too close after them: the try ends without a bite
  pick      {"mode": "seepick", "object": ...} to walk_wired; every new frame that sees the object near the last
            estimate updates it (projected with the joints and gravity logged at its capture time); walk_wired runs
            the policy, drives the jaw on the trained timeline and hands back to stand61 after the rise
  verify    after the hand-back, walk_wired's jaw_holding over VERIFY_S: holding -> hold, else retry
  hold      watch the jaw: holding lost for SLIP_S (the jaw closed past GRIP_MIN, i.e. the object fell out) is a slip
            -> the head searches and the next try starts from approach
At most --tries picks. A walk_wired guard trip (mode monitor) or stale state ends the run.

The policy was trained with the object at SPOT = (0.087, 0.0) m from the standing root (the foot-frame origin of
duck_kin) +-3-4 cm (sim: 80 % at +-3 cm, 71 % at +-5 cm, 31-39 % when the object moves before the bite).

  ~/.venvs/duck-policy/bin/python seepick.py --color orange          on the A7Z, walk_wired running, jaw calibrated
  ~/.venvs/duck-policy/bin/python seepick.py --color orange --t2      the pick is T2 (seepickpix61.onnx): the same phases,
                                                                      the pick command carries the ball's picture box
  ~/.venvs/duck-policy/bin/python seepick.py --color orange --t2 --hold-s 5   hold-on (cmu/pick_rise/ROBOT-TEST.md): T2
                                                                      keeps acting through the rise (rise_old false) and
                                                                      holds at phase HOLD_PHASE, short of walk_wired's
                                                                      hand-back to stand61; after 5 s held, monitor
                                                                      (hold the pose, torque on), never stand61
  ~/.venvs/duck-policy/bin/python seepick.py --color orange --t2 --hold-s 5 --policy r1   the same with pick revision r1
                                                                      (walk_brain.PICK_REVISIONS, seepickpix_r161.onnx):
                                                                      the remote's 「捡球：改版 1」 button
  ~/.venvs/duck-policy/bin/python seepick.py --color orange --dock    dock and kneel (dockpick.py): the ball 10-50 cm in
                                                                      front, no approach (the kneel misses in sim: see dockpick.py)
  ~/.venvs/duck-policy/bin/python seepick.py --color orange --dock-only   find the ball and dock to it, then stand: the
                                                                      remote's 「对位：走到球前」
  ~/.venvs/duck-policy/bin/python seepick.py --color green --dry     approach, aim and align only, no pick
  ~/.venvs/duck-policy/bin/python seepick.py --color green --observe 10   detections only, no motion
  ~/.venvs/duck-policy/bin/python seepick.py --color orange --stop-near --direct
        Shawn's flow of 2026-11-28 (constants block, BITE_X): the walk stops with the ball near the bite centre; inside
        the bite region it bites at once, else at most two planned moves (never backward), else the try ends
Distances printed for the person at the robot are "脚尖前 N cm" from the live toe line (toe_line, DuckKin.toe_front).

Pictures (FrameLog, fetch problems F07 / F14): every frame measure() takes is kept as the JPEG the detector saw, with
one line per sighting in index.jsonl beside it (phase, frame id, box, head joints, foot-frame x y, accepted or why
not), plus the newest frame when the bite command goes out and when the result is decided; in
~/duck-logs/pick-frames/<run stamp>/ (--frames-dir, --no-frames). The tree is held under FRAMES_CAP_BYTES by deleting
the oldest run folders before a run. A failed save is counted, never raised: positions, timings and decisions are the
same with pictures on or off.
"""
import argparse
import contextlib
import json
import math
import os
import pathlib
import signal
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import approach as ap  # noqa: E402
import duck_posture  # noqa: E402
import pick_lease  # noqa: E402

SPOT = (0.087, 0.0)        # m, foot frame: the trained object position (static grasp OBJECT_NOMINAL_XY)
PICK_WIN = 0.03            # m: |dx| and |dy| within this -> pick. Robot 2026-10-30: the pick at dx +1.1 dy -1.5 cm held
                           # (seepick_1030-032226); the picks at dx +4.6 (seepick_1030-044224) and dx +2.5 dy +4.9 cm
                           # (seepick_1030-044506) both came up empty, so the trained +-5 cm does not hold on the robot.
                           # Was 0.05 after seepick_1030-025920 (dx +4.1 cm: a blind 0.6 s walk burst lost the ball under the
                           # beak); now the align re-measures after every move instead (MAX_ALIGN), so a miss costs a turn
                           # or a burst, not the ball.
# T2 window, foot frame (t2-chain-20261101/README.md). Robot holds: T2 x 0.100 y -0.021, seepick61 x 0.098 y -0.015. Robot misses: T2 x 0.122
# y -0.005, seepick61 x 0.133 y 0 and x 0.112 y +0.049. As-built sim, real sphere (window_sweep.py): pad error at close grows with the offset,
# about 2 cm at dx +3 and 3 cm at dx +4, held 0 of 60 from dx +2 to +6. A wider window only bites air. Two holds: the centre is thin evidence.
# T2 closes at one spot whatever the ball (beak_at_close.py): run 9 missed at x 0.110 y -0.028 and x 0.102 y -0.007. x has no correction and stays
# about +-0.8 cm around the hold; head yaw (T2_YAW_M_RAD, walk_brain yaw_off) carries y within about +-1.8 cm of T2_Y. Sim yaw_sweep.py: dy -2 err 2.1 -> 0.8 cm.
T2_WIN_X = (0.090, 0.108)
T2_WIN_Y = (-0.045, 0.008)
T2_YAW_M_RAD = 0.060
T2_Y = -0.018              # m: where the creep and the turn steer the object; the two holds sat here, the walk veers about 2 cm per creep
NUDGE_FROM = 0.135         # m: from here in the creep is timed, and never stops on what it sees. Stop-on-sight gave 0.1 s and no move at 0.125 and
NUDGE_S = 1.2              # s  a walk until the ball left the picture at 0.124. Creeps of 1-1.5 s moved 1-5 cm (12 creeps, robot 2026-11-01)
AIM_MIN_FRAMES = 3         # T1 and T2: fewer frames than this is no sighting (x 0.037 width 8 mm from 2 frames ended run 8's good try)
AIM_GATE_M = 0.06          # m: T2's aim after a creep only takes detections this near the last sighting. Readings on the move are 1.5 cm off and the ball can
#                            shift 3 cm in y: a 4 cm gate threw out the real ball at the end of run 12's first creep, and it picked blind at dx +3.5
NEAR_LOOK_R = 0.17         # m: an object estimated nearer than this is aimed at with look_at (neck down, the head pitch
#                            that puts it mid picture); further out approach's aim_head
BACK_MAX_S = 1.2           # s: the step back ends here at the latest
# The standing look sweep. What the standing camera shows is the fact camera_floor_view_standing in
# microduck-sim/CURRENT-STATE.json (robot 2026-11-28, 1250 frames with the joints read at capture): there is no blind zone
# at the feet. The lowest look (approach.NEAR_HEAD) shows the floor along the picture's centre line from behind the toes
# (the toes stand at toe_line()) to short of the bite centre; a higher head pitch shows a stretch further out; one look
# is about 10 to 11 cm deep. A ball not seen in one look lies outside that look's stretch, nearer or further, so the aim
# never concludes "lost at the feet" from one empty look: it looks at the neighbouring stretches (sweep_looks), and only
# an empty sweep means the ball is not ahead.
LOWEST_LOOK_X = (-0.042, 0.023, 0.068)   # m: bottom edge, middle, top edge of the lowest look on the floor (the fact)
LOOK_DEPTH_M = 0.105       # m: one look's stretch along x (the fact: 10 to 11 cm)
SWEEP_OVERLAP_M = 0.01     # m: neighbouring looks share this much floor (the ball is 12 to 17 mm wide)
SWEEP_FAR_X = 0.25         # m: the sweep covers the floor out to here (the fact's furthest look ends at 0.247)
SWEEP_SAME_M = SWEEP_OVERLAP_M   # m: a sweep look whose middle is this near the look already taken is not taken again.
#                            No wider than the overlap, or the skipped look leaves a strip uncovered: with 0.03, a first
#                            look at the bite centre 0.087 (stretch 0.035-0.140) skipped the look at 0.111 and left
#                            x 0.140-0.153 unseen, where the ball of e2eb_a1 lay (0.153)


def sweep_mids():
    """Middles (foot-frame x) of the looks that together cover the floor from the lowest look's bottom edge to
    SWEEP_FAR_X: the lowest look, then each next look centred so that its stretch starts SWEEP_OVERLAP_M inside the
    previous one's far end. With the fact's figures: 0.023, 0.111, 0.206 (stretches -0.042..0.068, 0.058..0.163,
    0.153..0.258)."""
    mids, far = [LOWEST_LOOK_X[1]], LOWEST_LOOK_X[2]
    while far < SWEEP_FAR_X:
        m = far - SWEEP_OVERLAP_M + LOOK_DEPTH_M / 2
        mids.append(round(m, 4))
        far = m + LOOK_DEPTH_M / 2
    return tuple(mids)


SWEEP_XS = sweep_mids()


def sweep_looks(est_x, skip_x=None):
    """The sweep's look middles ordered from the estimate outward: the look nearest the estimate first, then the others
    by distance from it (the nearer one first on a tie). A middle within SWEEP_SAME_M of skip_x (a look already taken)
    is left out."""
    looks = sorted(SWEEP_XS, key=lambda m: (abs(m - est_x), m))
    return [m for m in looks if skip_x is None or abs(m - skip_x) > SWEEP_SAME_M]


TURN_CLEAR_X = 0.12        # m: no turn in place with the ball nearer than this: the turn shuffles the feet a few cm. Robot
#                            2026-11-28 (e2e_a1): ball measured at x 0.068 y -0.037, a 29 deg turn ended with the right toe
#                            against the ball and the step back after it kicked the ball away. Step back first, then turn
PICK_SEND_Y = False        # the pick is given y 0 for an object inside the window: the lower beak is 91 mm wide (ball centre
#                            +-39 mm still between the plates), and a measured y changes the bow (2026-11-28 lean-imu a4:
#                            y -0.010 given, neck -0.91 against -1.36 to -1.41 in the holds, empty bite; six picks at y 0 held)
PICK_TRACK = False         # a sighting during the bow does not move the pick's object: both mid-bow updates of 2026-11-28
#                            missed (lean a3 to x 0.127, lean-imu a5 to x 0.079) and one more fell (lean a5, x 0.0395)
BALL_W_M = (0.010, 0.024)  # m: floor width of a box that can be the ball (measured 13 to 17 mm on the robot 2026-11-28)
TOE_X = 0.055              # m: FALLBACK ONLY, for a caller with no robot state (robot_slow_moves.py's ball placements). The
#                            toes' x in the foot frame moves with the stance: 0.055 on 2026-11-12, 0.02 to 0.03 on 2026-11-28
#                            (FINDINGS item 3; Shawn: "球必须停在脚尖前 0–5 cm 这个明显是不对的"). Everything with a state uses
#                            toe_line(kin, st), the live front edge of the soles (DuckKin.toe_front)
BITE_Y = 0.025            # m: where the ball sits sideways for the bite. The frozen policy twists the trunk left through the
#                            hip yaws just before the jaws close: the beak's centre met the floor 2.3 to 3.3 cm left of the y
#                            it was given in 8 picks of 2026-11-28 (mean 2.7), so a ball at y 0 was held in the right corner
#                            and one at y -0.025 was missed (Shawn saw both). The window is centred here; the policy is still
#                            told y 0 (PICK_SEND_Y), the bite it made in every hold
AIM_NECK_READ = -0.52      # rad: the neck reads this with the aim's neck command (approach.NEAR_HEAD, -0.75), robot 2026-11-28
AIM_HEAD_READ_OFF = 0.16   # rad: with that neck the head pitch reads this much above its command (0.9 reads 1.06) ...
AIM_HEAD_READ_MAX = 1.42   # ... up to here (the lowest look, command 1.45)
AIM_YAW_MAX = 0.6          # rad: head yaw toward the estimate while standing for the aim
AIM_YAW_FROM_Y = 0.05      # m: an estimate further to the side than this turns the head toward it; nearer, the head stays
#                            straight (the picture is 20 cm wide on the floor) and the pick's measurement is taken at yaw 0
AIM_FIX_FRAC = 0.25        # the estimate further than this share of the picture from its middle, by the joints as they read
#                            after the settle: the head command is corrected once (the policy tracks head commands loosely)
AIM_FIX_SETTLE_S = 0.7     # s: settle after that correction
# An empty first look is followed by the sweep (sweep_looks). The one second look it replaces (7 cm along) covered only
# one neighbouring stretch: e2ec try 2 looked at x 0.05-0.15 with the ball cut at the bottom edge (x 0.06), then looked
# further out, away from it; e2eb_a1 arrived with the ball at x 0.153, looked with the lowest look (to 0.068), and
# stepped back twice from a ball it had called lost at the feet (Shawn: "球被踢走了好几次").
HEAD_STILL_DT, HEAD_STILL_RAD = 0.1, 0.05   # s, rad: a frame counts only when no head joint moved more than this over the
#                            0.1 s before it (0.5 rad/s). Robot 2026-11-28 e2ec: a frame taken while the neck dropped
#                            0.35 rad in 0.3 s read a ball at 0.090 m as 0.187 m, and two step backs stopped after 0.34 s
#                            on such readings ("x 0.102", "x 0.104" for a ball at 0.084)
# --goto: near-ball moves planned to a target pose (Shawn 2026-11-28: "它每次移动应该有一个目标位置和朝向区间，有了这个区间
# 以后再停下来，而不是随便动两下就再看"). From one standing measurement the ball is brought to (GOTO_X, BITE_Y) by at most
# four moves, each one command component with its own target and interval. A turn is closed on the IMU heading (stand
# sd 0.002 deg, gait sway +-2.1 deg, hence the filter). A step forward, back or sideways is closed on the ball's place
# in the foot frame: carried by the IMU heading and the command as the brain delivers it, corrected by every camera
# frame taken with the head still. The IMU alone cannot give the distance (accelerometer errors 2.3 to 13 cm on five
# robot moves, near-ball-20261128/robot-20261128/FINDINGS.md). These commands are slower than anything bw-s3-wh-2 was
# trained to follow (legged_gym zeroes commands under 0.2 m/s): --goto is for a walking policy trained on them (line N).
GOTO_X = 0.090             # m: where the moves leave the ball ahead (window 0.057 to 0.105, the holds sat at 0.098-0.100)
GOTO_TOL = 0.012           # m: a move's interval, the ball this near its target along the move's own axis
GOTO_YAW_TOL = math.radians(4)   # a turn's interval around its target heading
GOTO_VX, GOTO_VY, GOTO_VTH = 0.08, 0.07, 0.3   # m/s, m/s, rad/s: one component at a time
# A short move is sent slower so that its command lasts about GOTO_MIN_MOVE_S: the near-ball policy trains on commands
# held 0.4 s or longer, down to 0.04 m/s and 0.15 rad/s (cmu_press_commands.py NEAR_HOLD_S, NEAR_VX, NEAR_WZ).
GOTO_V_MIN, GOTO_VTH_MIN, GOTO_MIN_MOVE_S = 0.04, 0.15, 0.5
GOTO_SIDE_MAX = 0.06       # m: a ball further to the side than this is turned to; nearer, the body steps sideways
GOTO_TURN_CLEAR = 0.10     # m: no turn in place with the ball nearer than this (the toes swing about 3 cm in a 30 deg turn)
GOTO_MAX_M = 0.12          # m: the longest single move
GOTO_SETTLE_S = 0.6        # s: standing with the move's head pose before the first move (frames taken here count)
GOTO_PAUSE_S = 0.5         # s: zero command between two moves, the delivered command has decayed by then
GOTO_CMD_TAU = 0.09        # s: walk_wired's command filter (CMD_ALPHA 0.2 per 20 ms tick)
GOTO_CAM_GAIN = 0.3        # share of the gap to a camera sighting the carried ball position takes per frame
GOTO_GATE_M = 0.05         # m: a sighting further than this from the carried position is not the ball
GOTO_YAW_TAU = 0.25        # s: low-pass on the IMU heading for the stop decision of a turn
GOTO_PLANS = 3             # plans per try; still outside the pick window after them: no bite, the try ends
GOTO_LOOK_M = 0.035        # m: the head looks at most this far from the ball's target, so the ball ends near mid picture
GOTO_SIGHT_LOST_S = 0.6    # s: a step with no sighting of the ball for this long stops; the aim then measures standing
# --direct and --stop-near: the flow Shawn asked for on 2026-11-28: "我们现在approach停的比较远 导致后面做微调很困难 主要是刚起步
# 那会儿移动速度很难控制 但是一旦走起来似乎好控制一点 是不是不如索性停近一点 顶多挪两次 然后框定视野里面的一块区域 从脚尖多远到多远
# 多左到多右 如果不在这个区域里面就挪动一下 如果已经在了就直接叼 这个区域最好能大一点".
# --stop-near: the walk itself carries the ball to NEAR_STOP (approach.Approach stop_near: the stop is sent so that the
# coast ends there, and the last part of the walk steers the ball to its y), because from a standing start the policy moves
# 0 to 12 cm per short command while a walk already under way steers well.
# --direct: one standing measurement on arrival; inside the bite region (BITE_X, BITE_Y_RANGE) it bites at once (no align,
# no creep, no step back); outside it makes one planned move (one command component, --goto's closed loop) toward the
# region's centre and measures again, at most DIRECT_MAX_MOVES in a try, never a backward command.
BITE_X = (0.078, 0.098)        # m, foot frame (near, far): where the bite takes the ball. From the 19 bites of 2026-11-28
#                                (analysis-1128/region.json): 4 of the 5 holds lay at x 0.080 to 0.096 (the fifth at 0.127), 2 of 2 at 0.073-0.074
#                                missed, 0 of 5 at 0.111-0.115 held and 2 of those fell forward. Was (0.057, 0.105), the
#                                old pick window, until the takeover of 2026-11-28 (FETCH-PROBLEMS.json F18); the
BITE_Y_RANGE = (-0.002, 0.052)  # m (right, left): BITE_Y -+ BEAK_HALF_M, the span the straight bite covers (the 5 holds of
#                                 2026-11-28 evening lay at y -0.001 to +0.051; was (-0.005, 0.055) until then)
DIRECT_MAX_MOVES = 4           # moves between two step backs. Was 2: on 2026-11-29 14:52 the second press left the ball
#                                1.6 cm too far and the try ended without a bite.
DIRECT_BACKS = 5               # step backs a try may make (one is about 4 cm, BACK_STEP_M; a ball at the toes needs
#                                about 4 to reach direct_back_x, 0.20 m with the S3 table) when no move brings the ball in (too near, a gap under the
#                                shortest press, or DIRECT_MAX_MOVES used); after them the next try walks to it again
DIRECT_BACK_MARGIN = 0.01      # m: the step back ends this far beyond the shortest press's reach
NEAR_STOP = (SPOT[0], BITE_Y)  # m, foot frame: where --stop-near means the ball to rest after the stop's coast
PRESS_TABLE_S3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "press-table-s3.json")
#                                the S3 forward press on the robot (fetch-fusion-retest-1129: a 1.15 s press moved the
#                                ball 15.4 cm planned, 13.9 cm measured); --direct uses it when no --press-table is given


def direct_back_x(table):
    """Foot-frame x the direct flow steps back to: the far edge of the bite region plus the shortest press's distance
    plus DIRECT_BACK_MARGIN, so the next move is a forward press that ends inside the region."""
    return BITE_X[1] + press_distance(PRESS_S[0], table) + DIRECT_BACK_MARGIN
# --press (with --direct): the moves of the direct flow are the deployed walker's own presses (FETCH-PROBLEMS.json F08,
# F15; the N1 route review in battery-walk-20261122/TRAIN-CONTRACT.json). --goto's moves command 0.08 m/s forward and
# 0.07 m/s sideways (GOTO_VX, GOTO_VY) and turn as slowly as 0.15 rad/s; bw-s3-wh-2 lifts no foot under about 0.12 m/s
# (N0, simulator, 10 of 10 seeds), so on the robot those moves do nothing. It does step at vx 0.25 and vtheta 0.3. A press:
# the head goes to the walk default (approach.HEAD_FREE_S: a head-down start does not step reliably), the body stands
# quiet, then one command component: a turn at PRESS_VTH until the IMU heading has turned by the planned angle less the
# coast, or vx PRESS_VX for a time read from the press table for the gap to the bite region's centre. No distance is
# counted from the command while it walks (Shawn 2026-11-28: "走路指令和步速是完全不行的 ... 不能用这么计算距离"): the table
# is the robot's own measured press (robot_slow_moves.py --press writes it), and after every press the ball is measured
# again standing before anything else is decided. The walk to the ball stops further out (PRESS_STOP_R) so that the gap
# is one mid-table press, never a ball at the toes.
PRESS_VX, PRESS_VTH = 0.25, 0.3    # m/s, rad/s: the commands the walker steps at (robot-tested: CURRENT-STATE walking facts)
PRESS_LARGE_TURN_VTH = 0.45       # S3 turned both ways at this command on smooth tile; 0.30 stalled on long left turns
PRESS_START_TIMEOUT_S = 1.1
PRESS_STEP_CHANGE_RAD = 0.12
PRESS_TURN_START_RAD = math.radians(3.0)
PRESS_TURN_START_MAX_S = 3.0       # s: a turn may take this long to start turning (TB walkers, 2026-11-30)
PRESS_STEP_JOINTS = ("right_knee", "left_knee", "right_hip_pitch", "left_hip_pitch",
                     "right_ankle", "left_ankle")
PRESS_TABLE_SIM = dict(source="simulator (near-ball-20261128/moves_read.json, 10 seeds, head at the walk default); NOT "
                              "the robot: it read three logged robot presses low",
                       fwd=[[0.6, 0.0446], [1.0, 0.0880], [1.5, 0.1327]])   # [seconds at PRESS_VX, m walked], rising
PRESS_S = (0.4, 1.5)               # s: the shortest and longest forward press
PRESS_LAND_TOL = 0.008             # m: a press whose table distance misses the gap by more than this is not made
PRESS_HOME_S = 0.6                 # s standing with the head at the walk default before the move (robot_slow_moves.HOME_SETTLE_S)
PRESS_QUIET_MAX_S = 3.0            # s more at most waiting for a quiet trunk before the move
PRESS_POST_S = 2.0                 # s standing after the move before the aim looks down (robot_slow_moves.POST_S)
PRESS_TURN_LEAD = math.radians(4)  # the turn's command ends this much before its angle (the simulator's coast is 3.5 to 5.4 deg)
PRESS_STOP_R = 0.20                # m: with --press the walk stops with the estimate this far (approach.STOP_R is 0.145 and
#                                    left the ball at x 0.113-0.149; the stride coasts on, so it rests about 0.17-0.20: a gap
#                                    of 8 to 11 cm to the region's centre, the middle of the table)
HEAD_LOWER_RATE = 1.1              # rad/s per head joint: a head command that lowers the head (neck down, head pitch down)
#                                    is ramped at most this fast; raising and head yaw go out at once. Shawn 2026-11-28:
#                                    "往前低头太猛 导致一低头就失去平衡往前走几步找平衡", then "低头变成1s ... 除了低头速度
#                                    其他都不要限制" (robot_slow_moves.HEAD_RATE, where pick_map got it that evening; this
#                                    coordinator and its approach still jumped the neck 0.35 -> -0.75 in one tick)
HEAD_LOWER_SIGN = {"neck_pitch": -1.0, "head_pitch": 1.0}
HEAD_RAMP_DT_MAX = 0.25            # s: the longest gap between two writes the ramp counts (the approach rewrites an
#                                    unchanged command every 0.2 s; at 0.1 its look-down ran at half the rate)
HEAD_RAMP_DT_FIRST = 0.05          # s: the step counted for the first head write (one tick)
AIM_RAMP_SETTLE_S = 0.5            # s: the aim's settle lasts at least this long after the look-down ramp has ended (the
#                                    brain's head filter reaches a command in about 0.3 s); never under SETTLE_S in all
PRESS_YAW_JUMP = 0.35              # rad: a heading this far from the last tick's is not a reading (a brain row without a
#                                    quaternion reads yaw 0.0, approach.LogTail); the turn then keeps the last heading
PRESS_TURN_REAL = 0.25             # rad/s: what a turn at PRESS_VTH really turns at from a stand (a 3.5 s spin keeps about
#                                    50 deg on the robot, LOOK_TURN_S); the turn's time limit is 1.3 x angle / this + 1 s


def press_readback(kind, planned, turned_deg, motion_started):
    """Classify observed motion. A changed leg angle alone cannot establish travel."""
    if kind == "turn":
        error = abs(math.degrees(planned) - turned_deg)
        return "heading reached" if error <= math.degrees(PRESS_TURN_LEAD) else "heading missed"
    return "leg motion detected; travel unverified" if motion_started else "no leg motion detected"


def load_press_table(path):
    """The press table from a file: robot_slow_moves.py's result (its "press" block) or {"source", "fwd"}. fwd is
    [[seconds, m], ...] with at least two rows, rising in both columns."""
    with open(path) as f:
        d = json.load(f)
    if "press" in d and "table" in d["press"]:
        d = dict(source=f"robot_slow_moves --press, {os.path.basename(path)}", fwd=d["press"]["table"])
    fwd = sorted([float(t), float(m)] for t, m in d["fwd"])
    if len(fwd) < 2 or any(b[0] <= a[0] or b[1] <= a[1] for a, b in zip(fwd, fwd[1:])):
        raise ValueError(f"press table {path}: needs two or more rows rising in seconds and metres, got {fwd}")
    return dict(source=str(d.get("source", path)), fwd=fwd)


def press_distance(seconds, table):
    """m walked by a forward press of this length: the table's rows joined by straight lines, the end lines continued."""
    fwd = table["fwd"]
    i = max(0, min(len(fwd) - 2, sum(seconds > t for t, _ in fwd) - 1))
    (t0, m0), (t1, m1) = fwd[i], fwd[i + 1]
    return m0 + (m1 - m0) * (seconds - t0) / (t1 - t0)


def press_seconds(gap, table):
    """The press length (s, within PRESS_S) whose table distance is nearest the gap, or None when even that press
    would leave the ball more than PRESS_LAND_TOL from where it is wanted (a gap under the shortest press)."""
    fwd = table["fwd"]
    i = max(0, min(len(fwd) - 2, sum(gap > m for _, m in fwd) - 1))
    (t0, m0), (t1, m1) = fwd[i], fwd[i + 1]
    t = min(PRESS_S[1], max(PRESS_S[0], t0 + (t1 - t0) * (gap - m0) / (m1 - m0)))
    if press_distance(t, table) - gap > PRESS_LAND_TOL:
        return None
    return round(t, 2)


def ramp_lower(prev, target, dt):
    """target with its head-lowering moves limited to HEAD_LOWER_RATE * dt from prev (the head last written); raising,
    head yaw and keys prev lacks pass as they are."""
    if not prev:
        return dict(target)
    out, step = dict(target), HEAD_LOWER_RATE * max(0.0, min(dt, HEAD_RAMP_DT_MAX))
    for k, sign in HEAD_LOWER_SIGN.items():
        if k in target and prev.get(k) is not None:
            d = float(target[k]) - float(prev[k])
            if d * sign > step:
                out[k] = round(float(prev[k]) + sign * step, 4)
    return out


def toe_line(kin, st):
    """Foot-frame x (m) of the live toe line: the front-most sole vertex of either foot for this state's joints and
    gravity. TOE_X when there is no state (or a kinematics object without the feet)."""
    if st is None or not hasattr(kin, "toe_front"):
        return TOE_X
    return max(kin.toe_front(st["q"], st["gb"]))


def toe_text(x, y, toe):
    """The ball's place as the person at the robot reads it: from the live toe line, left or right of the middle."""
    side = "左" if y >= 0 else "右"
    return f"脚尖前 {(x - toe) * 100:.1f} cm、{side} {abs(y) * 100:.1f} cm"


def bite_inside(x, y):
    return BITE_X[0] <= x <= BITE_X[1] and BITE_Y_RANGE[0] <= y <= BITE_Y_RANGE[1]


WALK_TO_TOL = 0.012     # m: --walk-to bites a ball this near the bite region too ("走到差不多位置，然后就尝试去叼取")
WALK_TO_BACK_X = 0.25   # m: not near enough: step back until the ball is this far, then the next try walks to it
WALK_TO_BACKS = 1       # one continuous step back per try (p_back_walk_to), then the next try walks again
WALK_TO_BACK_MAX_S = 6.0   # s: the longest continuous step back (BACK_VX -0.4 stepped for 1.5-2 s runs on the robot,
#                            2026-11-12; about 4 cm per 1.2 s, so a ball at the toes reaches 0.25 m in about 5 s)


def bite_near(x, y, tol=WALK_TO_TOL):
    return (BITE_X[0] - tol <= x <= BITE_X[1] + tol
            and BITE_Y_RANGE[0] - tol <= y <= BITE_Y_RANGE[1] + tol)


BEAK_HALF_M = 0.027   # m: the ball centre may lie this far either side of BITE_Y and still be bitten straight.
#                       Shawn 2026-11-28: "鸭嘴有宽度 只要往前够 嘴的宽度够 就不需要做大幅度的身体左右拉扯 只要超过嘴的宽度才需要做"
#                       (r05: y -0.054 sent as it was, the trunk swung right and fell forward).
#                       Was 0.035 (lower beak 91 mm wide at its widest, the 12 mm ball's centre +-39 mm between the plates,
#                       4 mm margin) from 19:05 to 19:55 that day. The robot's bites do not reach that width. 19 bites of
#                       2026-11-28 (near-ball-20261128/robot-20261128/analysis-1128/region.json): the 5 holds lay at measured
#                       y -0.001 to +0.051, with the beak tip at most 3.0 cm to the side of the ball when the jaw began to
#                       close; at 3.6 cm (r02) and 4.0 cm (192020, ball at y +0.059) the bite was empty and the closing twist
#                       knocked the ball away (Shawn: "咬合的时候，球不在嘴部区域，而是在嘴部左侧 ... 用嘴角把球踢出 ... 至少你的
#                       嘴要覆盖到那个球才行吧"). Why the usable width is under the plate width is not measured; the tip passes
#                       the ball by only 1.5 to 2.5 cm, where the bill is narrower than at its widest (inference). The right
#                       edge has no straight bite on record beyond y -0.001


def bite_send_y(y):
    """The y given to the pick for a ball at y: 0 (the straight bite, whose beak centre lands at BITE_Y) while the ball
    lies within BEAK_HALF_M of BITE_Y; beyond it only the part past the beak's edge, so the body moves no further than
    needed to bring the ball inside the beak."""
    d = y - BITE_Y
    if abs(d) <= BEAK_HALF_M:
        return SPOT[1]
    return round(d - math.copysign(BEAK_HALF_M, d), 4)


def bite_centre():
    return sum(BITE_X) / 2.0, sum(BITE_Y_RANGE) / 2.0

BACK_STEP_M = 0.041        # m: one full step back (BACK_MAX_S) moves the body this far (robot 2026-11-28 back_t2, one sample)
BACK_BURSTS = 2            # step-back bursts a try may use for an object nearer than the pick window (Shawn 2026-11-28, lean a5:
#                            "往后微调一点位置，后退两步"); still too close after them: the try ends without a bite
PENDING_WAIT_S = 2.0       # s: a --pick-here aim that saw nothing waits this much longer while the detector holds an unconfirmed
#                            colour candidate (two learned passes at 0.74-1.05 s). Robot 2026-11-28 lean a5: the sighting at x 0.039,
#                            captured 0.1 s before the aim gave up, came back 0.12 s after the blind pick had started
BACK_VX = -0.4             # m/s: robot 2026-11-12, standing start: -0.25 for 2.5 s leaned back 5 deg and never stepped (actions
#                            under 0.13); -0.4 stepped from 0.4 s, 2 s and 1.5 s runs stayed up (max tilt 11.4 deg). The as-built
#                            sim steps back at -0.20, which the robot does not.
SIGHT_LOST_S = 0.4         # s: a creep or step back with no sighting of the object for this long stops. Robot 2026-11-12
#                            (seepick_1112f, recorded frames): the creep kept the lowest look, walk61 dropped the neck 0.3 rad
#                            more once it stepped, the ball left the top of the picture after 0.3 s, the creep walked its full
#                            1.5 s unseen and the left foot came down on the ball; the duck fell.
TRACK_GAIN = 0.2           # rad of head pitch per picture height of error, per sighting: the head follows the object while walking
BACK_GATE_M = 0.12         # m: detections this near the last sighting are the object while it moves away in the picture
BLIND_R = 0.15         # m: a missed ball last known nearer than this is looked for again where it was (aim and sweep,
#                            retry_here) before a new walk; further out the next try walks to it. The old reason (a
#                            standing picture that starts at 0.10-0.125 m, ruler 2026-10-30) no longer holds: standing,
#                            the robot sees the floor from behind its toes (camera_floor_view_standing).
PICK_FAR_X = 0.105         # m: the far edge of the pick window. Every robot hold sat at x 0.098-0.100 (10-30 03:22, 11-01 run 7);
#                            the bites of 2026-11-12 at x 0.110, 0.110, 0.112 and 0.125 closed on nothing (jaw to -1.1 deg at
#                            -18 mA; a held ball stops it at 10.1 deg, -117 mA), and the sim held 0 of 60 from dx +2 cm.
PICK_SLACK = 0.01          # m: T2 only, the fixed margin on the near edge of its window (a creep from there walks over the ball).
#                            The window does not widen after MAX_ALIGN moves: the bites beyond x 0.105 all closed on nothing
TURN_RATE = ap.VTH_SPIN     # rad/s in place (0.3; 0.5 rolled the duck over on carpet, robot 2026-11-06)
TURN_MIN = math.radians(8)  # a bearing under this is not worth a turn (the in-place turn coasts)
TURN_MAX_S = 3.0
LOOK_TURNS = (-1, -1, -1, -1, -1, -1, -1)   # body turns between head scans when nothing is in view: always the same way,
#                                     7 x about 50 deg = once round. Was (-1, -1, 1, 1, 1, 1): two right, then back through the
#                                     two directions already scanned before two left, from the days of the charger lead; on
#                                     the battery it only looked again where it had looked (Shawn 2026-11-12: "再转一次身就能
#                                     看到了，结果又转回去了"). The
LOOK_SETTLE_S = 0.7                 # head back at the default pose before the turn: run 8 fell in the one spin that began with the head ramping down from 1.33 rad
LOOK_TURN_S = 3.5                   # scan covers +-60 deg; a 3.5 s spin keeps about 50 deg on the robot (2026-11-01)
BURST_MAX_S = 1.5          # s: the creep toward a too-far object ends here at the latest (a standing-start walk61 moved
#                            0-5 cm per 0.6-0.9 s command on the robot 2026-10-30: the first steps are in place)
BURST_STOP_X = 0.125       # m: the creep stops when the object is measured here or nearer; walk61 coasts about 4 cm after a
#                            stop (approach.STOP_R), which lands it at the trained spot
MAX_ALIGN = 6              # align moves per try; still outside the pick window after them: no bite, the try ends. A
#                            standing-start burst moves 0-5 cm (robot 2026-10-30, seepick_1030-044506), so 3 was not enough
BURST_INSIDE_M = 0.02      # m: a creep that starts already inside BURST_STOP_X walks until the camera shows this much; it stopped on its first tick
#                            and moved nothing, six times, then picked at dx +3.5 cm and bit air (robot 2026-11-01)
AIM_N, AIM_S = 5, 3.0      # detections for the pick measurement, and the time allowed
SETTLE_S = 1.0             # after a stop, before measuring (approach.SETTLE_S is 1.2 after a walk)
TRACK_GATE = 0.04          # m: a detection further than this from the estimate during the pick is another object
TRACK_GATE_HERE = 0.08     # m: the gate on a --pick-here try, whose estimate is a person's guess (robot 2026-10-30: the
#                            guess was 11 cm off and three true sightings during the bend were gated away)
PIX_W, PIX_H = 640, 360    # the picture T2 reads
PIX_SEEN_S = 0.15          # s: a detection this recent counts as the newest frame's (the camera runs about 15-30 fps)
# --- pick-and-rise (Michael's flows: dockpick, steplook / pickrise, --hold-s / --policy). Where these differ from a
# variable above, the variable above is main's and the ALT_ copy is what the pick-and-rise flows run with (alt_flow) ---
ALT_PIX_SEEN_S = 0.5       # s: replaces PIX_SEEN_S's rule for alt_flow: no new frame processed for this long and the box no
#                            longer reads seen (a camera stall). "seen" is whether the newest processed frame had the object,
#                            as in training (T2-PIXEL.md, cmu_ball_dock_env_cfg: visible = the newest arrived frame's hit);
#                            staleness is the age slot's. PIX_SEEN_S ("captured under 0.15 s ago") failed on the robot
#                            2026-11-20 (DOCK-ROBOT-TEST-20261120.md): sightings reach measure() 0.16-0.18 s after capture,
#                            so the dock commander read visible 0 throughout
ALT_RESEED_PHASES = ("find", "aim", "dock")   # alt_flow: phases in which the colour track follows the head (measure)
PIX_BLIND_W = 16.0         # px: the width of the ball at about 10 cm when it has no detection (12 mm ball, robot frames)
CMD_PERIOD = 0.1           # s: the pick command is rewritten at least this often while the camera sees the object
PICK_MAX_S = 6.0           # the seeing pick takes 3.6 s to the hand-back (phase 0.9 x 4 s)
# Early hand-back of an EMPTY bite (--handback-early, off by default until it has run on the robot). Robot 2026-11-28, 19
# picks (near-ball-20261128/robot-20261128/analysis-1128/handback_early.py, handback_early.json): of the 15 picks that
# ended empty, 11 bowed a second time 2.6-3.4 s after the pick command while seepick61 ran on to phase 0.9 (the beak
# struck the floor 1-2 times, 4 fell, clock hand-backs up to 34.6 deg; one of the 11 had held the ball and lost it in that
# bow). On the 4 holds the trunk stood still at 9.3-10.5 deg and the clock hand-back took no stagger: a hold is never
# handed back early. The rule: once the bow was seen (pitch over HB_BOW_SEEN_DEG) and the pick phase is past HB_PHASE,
# the jaw reads empty (at or under HB_EMPTY_JAW_DEG), the trunk pitch is at or under HB_PITCH_DEG and |pitch rate| at or
# under HB_RATE_DEG_S on HB_ROWS successive brain rows: write walk at zero command with the walk default head. Replayed
# at this loop's 20 Hz on tonight's rows (test_handback_early.py, analysis-1128/handback_early_rows.json) it fires
# 0.13-0.35 s after the rise, 0.19-1.00 s before the second bow on all 10 picks that were empty at the bite and bowed
# again (the switch counted 0.1 s after the command), at 8.5-13.6 deg; never on a hold, never before the rise. It is not
# expected to remove the stagger: at 10-14 deg the walking policy's first action is 0.8-1.3 rad from its quiet stand
# (handback_early_parts.json: the trunk lean is the term).
HB_BOW_SEEN_DEG = 30.0     # deg nose down: the bite's bow (41-50 deg at the bite on all 19)
HB_PHASE = 0.44            # pick phase: the beaks have met (SP_JAW close_end 0.40); the rise ended at phase 0.425-0.525
HB_EMPTY_JAW_DEG = 4.0     # pick_map.HOLD_JAW_DEG: holds read 9.6-11.0 deg after the bite, empty bites -1.3 to -1.2
HB_PITCH_DEG = 14.0        # deg nose down (duck_posture pitch): the quiet empty trunks read 8.5-13.6 at the firing row
HB_RATE_DEG_S = 60.0       # |pitch rate| (gyro_body y, deg/s): the rise pitches back at 80-140 deg/s
HB_ROWS = 2                # successive distinct brain rows (50 Hz) meeting all of the above
HB_HEAD = {k: ap.DEFAULT_HEAD[k] for k in ("neck_pitch", "head_pitch", "head_yaw")}   # the walk default, zero head command
VERIFY_S = 0.5
SLIP_S = 0.2
HOLD_WATCH_S = 10.0        # watch for a slip this long after a pick, then done
HOLD_PHASE = 0.89          # hold-on: the pick's phase cap, just short of walk_wired.SP_DONE_PHASE (0.90, the hand-back)
HOLD_MAX_S = 10.0          # hold-on: the pick was trained only up to phase 0.90; sim holds 5 s, longer is untested
MONITOR = {"mode": "monitor"}   # hold the present pose, torque on (the remote's Space): hold-on never ends in stand61
DEFAULT_SIZE = 0.013       # m, the training mean width (BODY_SLOT_MEAN)
SIZE_RANGE = (0.008, 0.03)
BALL_WIDTH_OK = (0.009, 0.03)   # m, raw floor width of a box that can be the 12 mm ball; outside it the box is refused
#                                 (robot record: real ball boxes 12-19 mm; the two 8 mm "balls" of 2026-11-30 were carpet)


def ball_width_ok(a, b):
    """True when the box's bottom corners a, b (floor points, m) lie a ball's width apart, or cannot be projected."""
    return a is None or b is None or BALL_WIDTH_OK[0] <= math.dist(a, b) <= BALL_WIDTH_OK[1]

# OpenCV HSV (H 0-180). Orange is approach.py's tested range; the others are starting points to check on real frames
# (orange_target.py --hist on a snapshot).
# orange: robot 2026-11-12 (seepick_1112b, office light) the 12 mm ball read H 1-5, S 67-115 (median 90) at about 0.4 m, so S >= 120
# dropped the whole ball and the scan never saw it; S 70 / H 0 found only the ball (118 px) in the same frame, floor and cabinets clear.
# orange: the hue wraps through red (orange_target.detect takes lo hue > hi hue as a wrapped range). Robot 2026-11-28
# (back_t2): with the head lifted to look further out the camera showed the same ball at hue 174-177, saturation 69;
# (0, 70, 120)..(22, 255, 255) kept 5 % of it and the aim saw nothing while the ball sat in the picture
COLORS = {"orange": ((168, 60, 120), (22, 255, 255)), "yellow": ((22, 100, 120), (35, 255, 255)),
          "green": ((40, 80, 60), (85, 255, 255)), "blue": ((95, 100, 60), (130, 255, 255)),
          "red": ((170, 120, 90), (180, 255, 255)), "pink": ((145, 60, 120), (170, 255, 255))}
# pick-and-rise (alt_flow: pickrise.py, steplook.py, the dock) keeps the orange it ran with on the robot through 2026-11-24;
# main moved orange to the hue-wrapped range above on 2026-11-28 (back_t2). Same colours otherwise.
ALT_COLORS = dict(COLORS, orange=((0, 70, 120), (22, 255, 255)))


def near_accept(kin, st, w, h):
    """approach.below_horizon for the aim at the feet, with one exception to its own-foot zone (x under OWN_FOOT_X,
    |y| in OWN_FOOT_Y): a box that is round, whole in the picture, as wide as the ball on the floor and ahead of the
    toe's front edge is kept. The zone covers the near side of the pick window: robot 2026-11-28 (back_t2, back_t3) the
    ball lay in the picture at x 0.081 y +0.022, colour filter and learned detector both had it (score 0.8), and the
    zone dropped it as a foot, so the aim saw nothing twice. A foot is a 140 to 170 px blob or a long thin fragment.
    "Ahead of the toes" is the live toe line of this state (toe_line), not a fixed x: in the 2026-11-28 stance the toes
    sit at x 0.02-0.03, and a ball 1-1.5 cm ahead of the right toe (x 0.040) was dropped (FINDINGS item 3)."""
    base = ap.below_horizon(kin, st, w, h)
    if base is None:
        return None
    toe = toe_line(kin, st)

    def accept(x, y, bw, bh):
        if base(x, y, bw, bh):
            return True
        p = kin.pixel_to_ground(x + bw / 2.0, y + bh, st["q"], st["gb"], w, h)
        if p is None or not (toe <= p[0] < ap.OWN_FOOT_X and ap.OWN_FOOT_Y[0] < abs(p[1]) < ap.OWN_FOOT_Y[1]):
            return False   # not the own-foot zone ahead of the toes: base's verdict stands
        a = kin.pixel_to_ground(x, y + bh, st["q"], st["gb"], w, h)
        b = kin.pixel_to_ground(x + bw, y + bh, st["q"], st["gb"], w, h)
        if a is None or b is None or not BALL_W_M[0] <= math.dist(a, b) <= BALL_W_M[1]:
            return False
        whole = x > 2 and y > 2 and x + bw < w - 2 and y + bh < h - 2
        return whole and 0.75 <= bw / float(bh) <= 1.33
    return accept


def near_stop_kw(on):
    """approach.Approach keywords for --stop-near: the stop target, and the standing measure's box rule with the
    own-foot exception ahead of the live toe line (the bite centre lies in approach's own-foot zone)."""
    return dict(stop_near=NEAR_STOP, stand_accept=near_accept) if on else {}


def learned_decides(detect, phase):
    """True when the learned detector alone made this box on a standing frame (--detector yoloe, the aim): then where
    the box projects is not second-guessed. Shawn 2026-11-28: "为什么近处不能用yoloE一定要用颜色呢". Recorded frames with
    the feet in view (analysis-1128/yoloe-feet, 19 frames): on every sharp frame the model boxed the ball and its foot
    boxes scored 0.074 or less against the 0.10 cut; it boxed a foot only on 2 motion-blurred frames, and the aim
    takes no frame while the head moves. The colour filter boxed a foot on 14 of the 19, so its boxes keep the rule."""
    return phase == "aim" and bool(getattr(detect, "late_always", False))


def press_stop(app, on):
    """--press: the approach stops at PRESS_STOP_R (a learned detector alone already stops further, YW_STOP_R)."""
    if on and not getattr(app, "yw", False):
        app.stop_r = PRESS_STOP_R
    return app


def goto_speed(amount, lowest, highest):
    """Command size of one --goto move: `highest` for a long move, lower for a short one so the command lasts about
    GOTO_MIN_MOVE_S, never under `lowest` (the slowest command the near-ball policy trains on)."""
    return max(lowest, min(highest, amount / GOTO_MIN_MOVE_S))


class EarlyHandback:
    """The empty-bite hand-back rule (HB_* above) over walk_wired's state rows during one seeing pick; reset per pick."""

    def __init__(self):
        self.bow, self.phase, self.run, self.last_t = False, 0.0, 0, None

    def update(self, st):
        """True on the row where the rule fires. Each distinct brain row counts once (the coordinator polls at 20 Hz)."""
        if st.get("t") == self.last_t:
            return False
        self.last_t = st.get("t")
        if st.get("mode") != "seepick" or st.get("gb") is None:
            self.run = 0
            return False
        pitch = duck_posture.classify(st["gb"])[1]["pitch_deg"]
        self.bow = self.bow or pitch > HB_BOW_SEEN_DEG
        if st.get("sp_phase") is not None:
            self.phase = st["sp_phase"]   # a row without it keeps the last one seen
        gyro = st.get("gyro")
        jaw = st.get("jaw_deg")
        ok = (self.bow and self.phase >= HB_PHASE and jaw is not None and jaw <= HB_EMPTY_JAW_DEG
              and pitch <= HB_PITCH_DEG and gyro is not None and abs(math.degrees(gyro[1])) <= HB_RATE_DEG_S)
        self.run = self.run + 1 if ok else 0
        return self.run >= HB_ROWS


class SeePick:
    """The coordinator; camera, state, commands and the approach controller are injected (fakes in test_seepick.py).

    state() / state_at(t) return approach.parse_state dicts plus jaw_holding and sp_phase (SeeTail)."""
    hold_s = hold_t = policy = None   # hold-on and pick revision off unless __init__ sets them

    carry = None          # (x, y, IMU heading): where the ball was last known on the floor (keep, est_now)
    aim_key = None        # t_phase of the aim whose look has been chosen
    aim_est = SPOT        # the floor point that aim looks at
    aim_from = 1.0        # s into the aim phase from which frames are measured (SETTLE_S, later after a head correction)
    aim_fixed = False     # this aim has had its one head correction
    back_seen_t = None    # time of the last sighting during the step back in progress
    direct = False        # --direct (set in __init__)
    alt_flow = False      # pick-and-rise (Michael): run with the ALT_* variables (dockpick, steplook / pickrise, --hold-s, --policy)

    def __init__(self, kin, latest_frame, state, state_at, send, detect, make_approach, tries=3, dry=False,
                 now=time.time, log=print, pick_here=None, track_gate=None, t2=False, no_back=False, goto=False,
                 direct=False, handback_early=False, press=False, press_table=None, frames=None, fusion=False,
                 hold_s=None, policy=None):
        self.frames = frames               # FrameLog or None: the pictures behind the measurements (record only)
        self.t2 = t2
        # pick-and-rise (Michael): hold-on and the pick revision, both off unless given
        if policy is not None and not t2:
            raise ValueError("a pick revision (policy) needs t2")
        self.policy = policy      # walk_brain.PICK_REVISIONS name carried in the pick command; None = seepickpix61
        if hold_s is not None and not (t2 and 0 < hold_s <= HOLD_MAX_S):
            raise ValueError(f"hold-on needs t2 and 0 < hold_s <= {HOLD_MAX_S}")
        self.hold_s = hold_s      # hold-on: s the pick holds at HOLD_PHASE before monitor; None = hand back to stand61
        self.hold_t = None        # hold-on: when the phase reached HOLD_PHASE
        self.press = press and not t2      # --press: the direct flow's moves are presses (p_press), not --goto's
        direct = direct or self.press
        self.press_table = press_table or PRESS_TABLE_SIM
        self.unstarted_pass_at = None       # last close pass with no measured leg motion
        self.no_direct_back = False         # True: a too-near ball gets the old "past" press instead of a step back
        self.walk_to = False                # --walk-to: bite near the region at once, else step back and walk again
        self.pr = None                     # the press in progress
        self.handback_early = handback_early   # EarlyHandback on an empty bite (HB_*); off: the brain's clock only
        self.hb, self.hb_sent = EarlyHandback(), False
        self.direct = direct and not t2   # bite region at once, else at most DIRECT_MAX_MOVES moves (p_direct)
        goto, no_back = goto or self.direct, no_back or self.direct
        self.goto = goto             # align moves are planned to a target pose (plan_goto, p_goto), no creep or timed step
        self.g = None                # the plan in progress
        self.no_back = no_back       # never send the backward step (BACK_VX): for a walking policy with no robot record of
        #                              stepping back (S3 on the 918 g body, 2026-11-27); too close then ends the try
        self.kin, self.latest_frame, self.state_fn, self.state_at = kin, latest_frame, state, state_at
        self.send_fn, self.detect, self.make_approach = send, detect, make_approach
        self.tries, self.dry, self.now, self.log = tries, dry, now, log
        self.track_gate = track_gate  # m, overrides TRACK_GATE / TRACK_GATE_HERE when given
        self.pick_here = pick_here   # (x, y) foot frame: the object is already at the feet; the first try skips the
        #                              approach, aims there, sweeps when that look is empty, and picks on this estimate
        #                              when the whole sweep shows nothing (a person's word that it is there)
        self.helper = ap.Approach(kin, latest_frame, state, state_at, send, detect, now=now, log=lambda s: None,
                                  obj_radius=DEFAULT_SIZE / 2, fusion=fusion)
        self.localizer = self.helper if fusion else None
        self.last_command = None
        self.phase, self.t_phase, self.result = "start", now(), None
        self.app, self.try_n, self.align_n = None, 0, 0
        self.obj, self.meas, self.last_idx = None, [], None   # obj: dict x, y, size, t (capture time)
        self.turn = None          # (direction, target yaw change, start yaw)
        self.head, self.burst_m = None, None   # the aim head pose (kept during a creep), the last sighting during it
        self.cmd_t, self.picked_t, self.seen_pick = 0.0, None, False
        self.holding_since, self.lost_since = None, None
        self.trace, self.attempts = [], []
        self.blind_ok, self.blind_pick, self.last_y = False, False, 0.0   # T2: the creep ended this near; pick unseen; side it was last on
        self.aim_gate = None      # T2: the last sighting of the creep, which the next aim is gated on
        self.look_n = 0           # body turns made while looking for the object
        self.look_direction = None
        self.sight = None         # (x, y) of the last sighting (measure, or the approach's arrival) since the last search
        self.sight_t = None       # its capture time (measure only; dockpick)
        self.pix_seen, self.pix_frame_t = False, None   # the newest processed frame had the object; when it was processed
        self.backs = 0           # step-back bursts made in this try (BACK_BURSTS)
        self.back_to = SPOT[0]    # m: the step back ends once the ball is measured this far out (p_back)
        self.back_yaw = None      # IMU heading at the start of the step back in progress
        self.sweep = None         # the sweep looks still to take (foot-frame x of their middles) once the aim's first
        #                           look showed nothing; None: no sweep under way
        self.sweep_x = None       # the middle of the sweep look in progress (None: the aim's own look at the estimate)
        self.sweep_y = 0.0        # the side the sweep looks at (the estimate's y)
        self.sweep_n = 0          # looks in the sweep under way
        self.here_blind = False   # --pick-here: the given estimate may still be bitten unseen (no move has been made since)
        self.pick_late = False    # the pick ran past PICK_MAX_S and has not handed back yet
        self.rock_t, self.step_t = -1e9, None   # last time |trunk gyro| > ap.STILL_GYRO; the previous step's time
        self.rock_hard_t = -1e9   # last time |trunk gyro| > ap.HEAD_SWING_GYRO
        self.aim_out = False      # this aim phase has sent its head pose on a calm body (rocking counts above HEAD_SWING_GYRO)
        self.head_sent = None     # the head pose of the last walk command written, by this coordinator or its approach

        self.head_goal, self.head_sent_t = None, None   # the head a command asked for; when head_sent was written

        def send_keep(cmd, _raw=send):
            if cmd.get("mode") == "walk":
                head = cmd.get("head")
                if head:   # lowering is ramped (HEAD_LOWER_RATE). A joint the last write did not name (the approach's
                    # walking head has no neck key; nothing sent yet; after a pick) starts from the joint as it reads
                    prev = dict(self.head_sent or {})
                    if any(prev.get(k) is None for k in HEAD_LOWER_SIGN):
                        st0 = self.state_fn()
                        for k in HEAD_LOWER_SIGN:
                            if prev.get(k) is None and st0 and st0["q"].get(k) is not None:
                                prev[k] = float(st0["q"][k])
                    t = self.now()
                    self.head_goal = dict(head)
                    cmd = dict(cmd, head=ramp_lower(prev, head, t - self.head_sent_t if self.head_sent_t else HEAD_RAMP_DT_FIRST))
                    self.head_sent_t = t
                self.head_sent = cmd.get("head")
            else:   # the pick moves the head itself and hands it back at the walk default: the next look-down is
                self.head_sent, self.head_sent_t = None, None   # ramped from the joints as they then read
            _raw(cmd)
            self.last_command = cmd
        self.send_fn = send_keep

    # --- helpers -----------------------------------------------------------------------------------------------
    def enter(self, phase, why=""):
        self.log(f"[{self.now():.1f}] {self.phase} -> {phase}{': ' + why if why else ''}")
        self.trace.append(dict(t=self.now(), phase=phase, why=why))
        self.phase, self.t_phase = phase, self.now()
        self.aim_out = False
        if phase == "pick":
            self.hb, self.hb_sent = EarlyHandback(), False
            o = self.obj or {}
            self.frame_event("bite", why=why, x=o.get("x"), y=o.get("y"))
        if phase == "back":
            # heading when the step back starts. It was only reset by a tick within 0.05 s of the phase start, which
            # never came: every later step back reported its turn from the first one's start (e2ec: "+24.5", "-41.3")
            self.back_yaw, self.back_seen_t = None, None

    def frame_event(self, kind, **info):
        """The newest camera frame at a moment of the pick, kept by FrameLog (no wait, never raises)."""
        if self.frames is None:
            return
        try:
            self.frames.event(kind, self.latest_frame(), self.now(), ap.FRAME_MAX_AGE_S, try_n=self.try_n, **info)
        except Exception:  # noqa: BLE001: a record, never a reason to stop the pick
            self.frame_failed()

    def frame_failed(self):
        with contextlib.suppress(Exception):
            self.frames.failed += 1

    def finish(self, ok, why, stop=True):
        self.result = dict(ok=ok, why=why, tries=self.try_n, attempts=self.attempts)
        if stop:
            self.send_fn({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0})
        self.enter("done" if ok else "failed", why)

    def head_lowering(self):
        """The head-lowering ramp has not reached the head last asked for (send_keep)."""
        g, h = self.head_goal, self.head_sent
        return bool(g and h and any(k in g and h.get(k) is not None and abs(float(g[k]) - float(h[k])) > 1e-3
                                    for k in HEAD_LOWER_SIGN))

    def stand(self, head=None):
        cmd = {"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0}
        if head:
            cmd["head"] = {k: v for k, v in head.items() if k in ("head_pitch", "head_yaw", "neck_pitch")}
        self.send_fn(cmd)

    def new_approach(self):
        app = self.make_approach()
        self._approach_trace_index = 0
        if self.localizer is not None:
            # A body turn or a new approach must keep the pose history and last ball observation.
            app.bf, app.legs = self.localizer.bf, self.localizer.legs
            app.fusion_read({"t": app.bf.t, "yaw": self.localizer.est_yaw})
            self.localizer = app
        return app

    def fused_position(self, st):
        if self.localizer is None:
            return None
        e = self.localizer.bf.estimate(st["t"])
        return None if e is None else e[:2]

    def update_localization(self, st):
        loc = self.localizer
        if loc is not None and st.get("ok", True) and (loc.bf.t is None or st["t"] > loc.bf.t):
            loc.cmd = st.get("cmd", self.last_command)
            loc.fusion_predict(st)

    def _alt_measure(self, st, gate=None, gate_m=None):
        """alt_flow (pick-and-rise): the measurement the dock and pick-and-rise ran with on the branch, unchanged: new frame
        -> (x, y, width, capture time) of the object centre in the capture-time foot frame, or None. Main's _measure
        adds the head-still skip, the ball-width and under-body box rules and the fusion localizer."""
        fr = self.latest_frame()
        if fr is None:
            return None
        frame, t_cap, idx = fr
        if idx == self.last_idx or self.now() - t_cap > ap.FRAME_MAX_AGE_S:
            return None
        self.last_idx = idx
        self.pix_seen, self.pix_frame_t = False, self.now()
        sc = self.state_at(t_cap) or st
        h, w = frame.shape[:2]
        if self.phase in ALT_RESEED_PHASES and self.sight is not None and hasattr(self.detect, "reseed"):
            # the head moves (scan poses, the aim, the commander): carry the colour track to where the last sighting is
            # in this frame, or every head move puts the ball past ball_detect.TRACK_PX and only the slow learned pass
            # finds it again, by when the head has moved on
            sx, sy = self.sight_in(sc)
            uv = self.kin.ground_to_pixel(sx, sy, sc["q"], sc["gb"], w, h, z=self.helper.obj_radius)
            if uv is not None:
                self.detect.reseed(float(uv[0]), float(uv[1]))
        # while the robot bites, only a box from this very frame counts: a background box is about a second old. The
        # aim, the dock and the dock's find take it with the state of its own frame (its capture time is the box's age).
        # The dock's find needs it: a scan pose looks for 1.0 s and a learned pass takes 1.1-1.25 s, so the confirmation
        # comes after the head has moved on (robot 2026-11-20: the A7Z's find took sightings 1.2 s old)
        det = self.helper.detect_at(frame, sc, w, h, late_ok=self.phase in ("aim", "dock", "find"))
        if det is None:
            return None
        if det.get("ctx") is not None and det["ctx"] is not sc:
            sc = det["ctx"]
            t_cap = sc["t"]
        x0, y0, bw, bh = det["bbox"]
        a = self.kin.pixel_to_ground(x0, y0 + bh, sc["q"], sc["gb"], w, h, z=0.0)
        b = self.kin.pixel_to_ground(x0 + bw, y0 + bh, sc["q"], sc["gb"], w, h, z=0.0)
        size = DEFAULT_SIZE if a is None or b is None else float(np.clip(math.dist(a, b), *SIZE_RANGE))
        self.helper.obj_radius = size / 2
        p = self.helper.project(det, sc, w, h)
        if p is None or p[0] < 0.03:   # the duck's own coloured parts project under the body
            return None
        gate_given = gate_m
        gate_m = TRACK_GATE_HERE if (self.pick_here is not None and self.app is None) else TRACK_GATE
        gate_m = gate_given if gate_given is not None else gate_m
        if self.track_gate is not None:
            gate_m = self.track_gate   # --track-gate; 0 keeps the given estimate and only records what the camera saw
        if callable(gate):   # the estimate in the foot frame of this frame's capture time (dockpick: carried by odometry)
            gate = gate(float(t_cap))
        if gate is not None and math.hypot(p[0] - gate[0], p[1] - gate[1]) > gate_m:
            if self.phase == "pick":
                self.seen_elsewhere = (float(p[0]), float(p[1]), float(t_cap))   # the bite may have knocked it there
            self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, gated=[p[0], p[1]], t_cap=float(t_cap),
                                   bbox=[int(v) for v in det["bbox"]], u=float(det.get("base_cx", det["cx"])),
                                   v=float(y0 + bh), w=w, h=h, q=sc["q"], gb=list(sc["gb"])))  # cam_calib obs row
            return None
        m = dict(x=float(p[0]), y=float(p[1]), size=size, t=float(t_cap), cut=bool(p[2]), frame=idx,
                 u=float(x0 + bw / 2), v=float(y0 + bh / 2), w=float(bw))
        self.trace.append(dict(t=self.now(), phase=self.phase, meas=m))
        self.sight, self.sight_t = (m["x"], m["y"]), m["t"]
        self.pix_seen = True
        return m

    def measure(self, st, gate=None, gate_m=None):
        """Return a new sighting, using the current foot frame with fusion and the capture-time frame otherwise.
        With a FrameLog every frame taken here is kept with what was made of it (_measure fills rec, nothing else)."""
        if self.alt_flow:   # pick-and-rise keeps the branch's measurement (_alt_measure)
            return self._alt_measure(st, gate, gate_m)
        self.update_localization(st)
        if self.frames is None:
            return self._measure(st, gate, gate_m, None)
        rec = {}
        m = self._measure(st, gate, gate_m, rec)
        if rec:   # a new frame was taken (not the same frame again, not a stale one)
            try:
                self.frames.sighting(rec, m, self.now())
            except Exception:  # noqa: BLE001: a record, never a reason to stop the pick
                self.frame_failed()
        return m

    def _measure(self, st, gate, gate_m, rec):
        fr = self.latest_frame()
        if fr is None:
            return None
        frame, t_cap, idx = fr
        if idx == self.last_idx or self.now() - t_cap > ap.FRAME_MAX_AGE_S:
            return None
        self.last_idx = idx
        self.pix_seen, self.pix_frame_t = False, self.now()
        sc = self.state_at(t_cap) or st
        if rec is not None:
            rec.update(fr=frame, frame=idx, t_cap=float(t_cap), phase=self.phase, try_n=self.try_n,
                       head=frame_head(sc), why="no box")
        if self.phase in ("aim", "back", "burst", "goto"):
            was = self.state_at(t_cap - HEAD_STILL_DT)
            if was is not None and was is not sc and any(
                    abs(sc["q"][k] - was["q"][k]) > HEAD_STILL_RAD for k in ("neck_pitch", "head_pitch", "head_yaw")):
                self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, skipped="head moving", t_cap=float(t_cap)))
                if rec is not None:
                    rec["why"] = "head moving"
                return None
        h, w = frame.shape[:2]
        if self.alt_flow and self.phase in ALT_RESEED_PHASES and self.sight is not None and hasattr(self.detect, "reseed"):
            # the head moves (scan poses, the aim, the commander): carry the colour track to where the last sighting is
            # in this frame, or every head move puts the ball past ball_detect.TRACK_PX and only the slow learned pass
            # finds it again, by when the head has moved on
            sx, sy = self.sight_in(sc)
            uv = self.kin.ground_to_pixel(sx, sy, sc["q"], sc["gb"], w, h, z=self.helper.obj_radius)
            if uv is not None:
                self.detect.reseed(float(uv[0]), float(uv[1]))
        # while the robot moves or bites, only a box from this very frame counts: a background box is about a second old.
        # The aim, and dockpick's dock and find, take it with the state of its own frame (its capture time is the box's
        # age). The dock's find needs it: a scan pose looks for 1.0 s and a learned pass takes 1.1-1.25 s, so the
        # confirmation comes after the head has moved on (robot 2026-11-20: the A7Z's find took sightings 1.2 s old)
        det = self.helper.detect_at(frame, sc, w, h, late_ok=self.phase in ("aim", "dock", "find"),
                                    accept=near_accept(self.kin, sc, w, h) if self.phase == "aim" else None)
        if det is None:
            return None
        if det.get("ctx") is not None and det["ctx"] is not sc:
            sc = det["ctx"]
            t_cap = sc["t"]
            if rec is not None:   # a background detector's box carries the state of ITS frame (maybe an earlier one)
                with contextlib.suppress(Exception):
                    rec.update(box_t_cap=float(t_cap), head=frame_head(sc))
            if self.phase == "aim" and t_cap < self.t_phase:
                # a late box from a frame taken before this aim began, that is before the stop or the turn it follows
                # (e2ec run 2: one of an aim's five frames was 8.8 s old, from before the turn)
                self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, skipped="box from before this aim",
                                       t_cap=float(t_cap)))
                if rec is not None:
                    rec["why"] = "box from before this aim"
                return None
        x0, y0, bw, bh = det["bbox"]
        if rec is not None:
            rec.update(bbox=[int(v) for v in det["bbox"]], why="projects under the body")
        a = self.kin.pixel_to_ground(x0, y0 + bh, sc["q"], sc["gb"], w, h, z=0.0)
        b = self.kin.pixel_to_ground(x0 + bw, y0 + bh, sc["q"], sc["gb"], w, h, z=0.0)
        if not ball_width_ok(a, b):
            # robot 2026-11-30 12:43 (e2e_1130c): YOLOE boxed an 11 x 14 px carpet tuft at the frame's top edge, about
            # 7 mm wide on the floor; it was clipped to 8 mm and taken as the ball 16 cm ahead while the ball lay behind
            if rec is not None:
                rec["why"] = f"width {math.dist(a, b) * 1000:.0f} mm is not the 12 mm ball"
            return None
        size = DEFAULT_SIZE if a is None or b is None else float(np.clip(math.dist(a, b), *SIZE_RANGE))
        self.helper.obj_radius = size / 2
        p = self.helper.project(det, sc, w, h)
        if rec is not None and p is not None:
            rec.update(x=float(p[0]), y=float(p[1]), size=size)
        if p is None:
            return None
        if not learned_decides(self.helper.detect, self.phase) and p[0] < ap.UNDER_BODY_X and (
                p[0] < ap.BESIDE_X_MIN or not ap.ball_box(
                    det["bbox"], None if a is None or b is None else math.dist(a, b), w, h)):
            return None   # the duck's own coloured parts project behind the toe line; a ball-shaped box there is the
            #               ball (approach.Approach.look, robot 2026-11-28 21:17: the ball between the toes was dropped)
        gate_given = gate_m
        gate_m = TRACK_GATE_HERE if (self.pick_here is not None and self.app is None) else TRACK_GATE
        gate_m = gate_given if gate_given is not None else gate_m
        if self.track_gate is not None:
            gate_m = self.track_gate   # --track-gate; 0 keeps the given estimate and only records what the camera saw
        if callable(gate):   # the estimate in the foot frame of this frame's capture time (dockpick: carried by odometry)
            gate = gate(float(t_cap))
        if ((self.localizer is None or self.track_gate is not None) and gate is not None
                and math.hypot(p[0] - gate[0], p[1] - gate[1]) > gate_m):
            if rec is not None:
                rec.update(why="outside the tracking gate", gate=[float(gate[0]), float(gate[1]), float(gate_m)])
            if self.phase == "pick":
                self.seen_elsewhere = (float(p[0]), float(p[1]), float(t_cap))   # the bite may have knocked it there
            self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, gated=[p[0], p[1]], t_cap=float(t_cap),
                                   bbox=[int(v) for v in det["bbox"]], u=float(det.get("base_cx", det["cx"])),
                                   v=float(y0 + bh), w=w, h=h, q=sc["q"], gb=list(sc["gb"])))  # cam_calib obs row
            return None
        xy = p[:2]
        if self.localizer is not None:
            loc = self.localizer
            if loc.bf.t is None:
                return None
            t_cap = float(sc["t_cap"] if sc.get("t_cap") is not None else t_cap)
            gyro = sc.get("gyro")
            quality = dict(cut=bool(p[2]), walking=self.phase in ("press", "goto", "back", "burst"),
                           head_rate=loc.head_rate(sc, t_cap),
                           gyro=None if gyro is None else float(np.linalg.norm(gyro)))
            update = loc.bf.update(t_cap, xy, quality)
            loc.fusion_read(st)
            status = loc.bf.status(st["t"])
            self.trace.append(dict(t=self.now(), phase=self.phase, frame=idx, t_cap=t_cap,
                                   projected=list(xy), fusion=update, estimate=loc.est,
                                   sigma_m=status["sigma"], sight_age_s=status["age"]))
            if not update["accepted"]:
                if rec is not None:
                    rec["why"] = str(update["why"])
                return None
            xy = loc.est
        m = dict(x=float(xy[0]), y=float(xy[1]), size=size, t=float(t_cap), cut=bool(p[2]), frame=idx,
                 u=float(x0 + bw / 2), v=float(y0 + bh / 2), w=float(bw))
        self.trace.append(dict(t=self.now(), phase=self.phase, meas=m))
        self.sight = (m["x"], m["y"])
        self.sight_t, self.pix_seen = m["t"], True   # dockpick, and the pick-and-rise T2 box (ALT_PIX_SEEN_S)
        if rec is not None:
            rec["why"] = None
        return m

    def sight_in(self, sc):
        """The last sighting in the foot frame of state sc (a standing robot: where it was seen)."""
        return self.sight

    def pick_cmd(self):
        o = self.obj
        obj = {"x": round(o["x"], 4), "y": round(o["y"], 4), "size": round(o["size"], 4), "t": o["t"]}
        if not self.t2 and not PICK_SEND_Y:
            obj["y"] = bite_send_y(o["y"])   # straight bite while the ball is between the beaks; else only the excess
        if self.t2:
            obj.update(self.pix_box(o), yaw_off=round((o["y"] - T2_Y) / T2_YAW_M_RAD, 3))
        cmd = {"mode": "seepick", "phase": 1.0, "object": obj}
        if self.hold_s is not None:
            cmd.update(phase=HOLD_PHASE, rise_old=False)
        if self.policy is not None:
            cmd["policy"] = self.policy
        return cmd

    def pix_box(self, o):
        """T2's picture slots: the last detection's box, seen by PIX_SEEN_S, or ALT_PIX_SEEN_S for alt_flow. A
        ball under the picture (blind zone, no detection) reads as its projection clamped to the edge, the hand-over of
        training (T2-PIXEL.md, brain_sim_check.PixCamera.start)."""
        now = self.now()
        if "u" in o:
            if self.alt_flow:   # ALT_PIX_SEEN_S: the newest processed frame had it, and frames are still coming
                seen = self.pix_seen and self.pix_frame_t is not None and now - self.pix_frame_t < ALT_PIX_SEEN_S
            else:
                seen = now - o["t"] < PIX_SEEN_S
            return {"u": round(o["u"], 2), "v": round(o["v"], 2), "w": round(o["w"], 2), "seen": seen}
        st = self.state_fn()
        p = self.kin.ground_to_pixel(o["x"], o["y"], st["q"], st["gb"], PIX_W, PIX_H, z=0.0) if st else None
        u, v = (PIX_W / 2, PIX_H - 1) if p is None else (min(max(p[0], 0.0), PIX_W - 1), min(max(p[1], 0.0), PIX_H - 1))
        return {"u": round(float(u), 2), "v": round(float(v), 2), "w": PIX_BLIND_W, "seen": False}

    # --- the machine -------------------------------------------------------------------------------------------
    def step(self):
        now = self.now()
        st = self.state_fn()
        if st is None or now - st["t"] > ap.STATE_MAX_AGE_S:
            if now - self.t_phase > ap.STALE_START_S:
                self.finish(False, "no fresh walk_wired state")
            return
        if self.phase not in ("start", "approach", "done", "failed") and st["mode"] in ("monitor", "stand"):
            # a guard (tilt, action limit) or a person stood it down: writing walk back would hand a fallen or tilted
            # robot to the policy again (2026-11-06: aim kept writing walk to a duck lying at 50 deg)
            self.finish(False, f"walk_wired is in {st['mode']} mode (a guard trip or a manual command)", stop=False)
            return
        if self.phase not in ("approach", "done", "failed"):
            self.update_localization(st)
        dt, self.step_t = (now - self.step_t if self.step_t is not None else 0.0), now
        w = math.sqrt(sum(g * g for g in st["gyro"])) if st.get("gyro") is not None else 0.0
        if w > ap.STILL_GYRO:
            self.rock_t = now
        if w > ap.HEAD_SWING_GYRO:
            self.rock_hard_t = now
        # once the aim pose is out on a calm body, its own swing (up to 1.01 rad/s, approach.HEAD_SWING_GYRO) is not
        # rocking: counted at STILL_GYRO it lifted the head and the aim bobbed (robot 2026-11-28, 9 bobs in aim)
        rock_t = self.rock_hard_t if (self.phase == "aim" and self.aim_out) else self.rock_t
        if self.phase in ("aim", "align") and now - rock_t < ap.STILL_S:
            # no new look-down head pose and no pick start on a rocking body (2026-11-06: the aim lowered the head to 1.4
            # right after a turn in place, trunk gyro 1-1.5 rad/s, and the duck fell); the phase clock pauses. The head
            # stays where the last command put it: this pause used to write a command with no head pose, so after a
            # creep or a step back (head low) the head swung up from 1.36 to 0.48 rad and the trunk turned 16 to 24 deg
            # in the stop, five times in two runs; the ball left the picture or was kicked (robot 2026-11-28 e2ec)
            self.aim_out = False
            self.stand(self.head_sent)
            self.t_phase += dt
            return
        getattr(self, "p_" + self.phase)(st, now)

    def p_start(self, st, now):
        if st.get("jaw_deg") is None and not self.dry:
            self.finish(False, "the jaw is not calibrated or not read (jaw_deg missing in walk_wired's log)", stop=False)
            return
        if self.pick_here is not None:
            self.try_n, self.align_n, self.app, self.meas = 1, 0, None, []
            self.backs, self.here_blind = 0, True
            self.enter("aim", f"try 1: pick here, estimate x {self.pick_here[0]:.3f} y {self.pick_here[1]:.3f}")
            return
        self.next_try("start")

    def retry_here(self, why):
        """Another try at the object's last known position without a walk (BLIND_R): after a miss or a slip it aims
        there again, and an empty look starts the sweep; not found there, the next try walks. Counts as a try."""
        if self.try_n >= self.tries:
            self.finish(False, f"{self.tries} tries used ({why})")
            return
        self.try_n += 1
        self.blind_ok, self.blind_pick, self.aim_gate = False, False, None
        self.align_n, self.meas, self.backs = 0, [], 0
        self.sweep_reset()
        self.enter("aim", f"try {self.try_n}: {why}")

    def next_try(self, why):
        if self.try_n >= self.tries:
            self.finish(False, f"{self.tries} tries used ({why})")
            return
        self.try_n += 1
        self.blind_ok, self.blind_pick, self.aim_gate = False, False, None
        self.align_n, self.backs, self.here_blind = 0, 0, False
        self.sight = None
        self.sweep_reset()
        self.carry = None
        self.app = self.new_approach()
        self.enter("approach", f"try {self.try_n}: {why}")

    def time_limit(self, why):
        """The run's time limit (--max-s). A pick in progress is not written over: walk_wired hands back first (p_pick
        bounds that), then the next call finishes the run. True once the run is finished."""
        if self.phase == "pick":
            return False
        self.finish(False, why)
        return True

    def sweep_reset(self):
        """No sweep under way: the next aim starts with its own look at the estimate."""
        self.sweep, self.sweep_x, self.sweep_n = None, None, 0

    def p_approach(self, st, now):
        self.app.step()
        if self.localizer is not None:
            self.trace.extend(self.app.trace[self._approach_trace_index:])
            self._approach_trace_index = len(self.app.trace)
        if self.app.phase == "done":
            self.meas = []
            if self.app.result.get("x") is not None:
                self.sight = (self.app.result["x"], self.app.result["y"])
                self.keep(self.sight[0], self.sight[1], st)
            elif getattr(self.app, "est", None) is not None:
                self.carry = (self.app.est[0], self.app.est[1], getattr(self.app, "est_yaw", st.get("yaw", 0.0)))
            self.enter("aim", f"arrived at x {self.app.result.get('x')} y {self.app.result.get('y')}")
        elif self.app.phase == "failed":
            why = self.app.result.get("why")
            if "stand mode" in why:   # a guard stood it down, usually a fall: no try can run (run 10 burned three in 0.8 s)
                self.finish(False, why, stop=False)
                return
            if why == ap.LOST_AT_FEET:
                # the walk stopped near the ball and its look at the stop did not show it. That look covers one stretch
                # of about 10 cm (camera_floor_view_standing): the ball is nearer or further, never "under the picture".
                # The aim looks at the walk's last estimate and sweeps from there; no step back on a ball not seen
                # (e2eb_a1, 2026-11-28: two step backs from a ball at x 0.153 the lowest look did not reach)
                if getattr(self.app, "est", None) is not None:
                    self.carry = (self.app.est[0], self.app.est[1], getattr(self.app, "est_yaw", st.get("yaw", 0.0)))
                self.obj, self.meas = None, []
                self.sweep_reset()
                self.enter("aim", "approach stopped near the ball without a sighting: aim and sweep")
                return
            if why == ap.NOT_IN_VIEW and self.look_n < len(LOOK_TURNS):   # looking around does not use up a pick try
                estimate = self.fused_position(st)
                self.look_direction = None if estimate is None else (1 if estimate[1] >= 0 else -1)
                self.enter("look", f"nothing in view: body turn {self.look_n + 1} of {len(LOOK_TURNS)}")
            else:
                self.next_try(f"approach: {why}")

    def p_look(self, st, now):
        if now - self.t_phase < LOOK_SETTLE_S:
            self.stand()
            return
        if now - self.t_phase >= LOOK_SETTLE_S + LOOK_TURN_S:
            self.stand()
            self.look_n += 1
            self.app = self.new_approach()
            self.enter("approach", "scan again")
            return
        direction = self.look_direction or LOOK_TURNS[self.look_n] * (-1 if self.last_y > 0 else 1)
        self.send_fn({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": direction * TURN_RATE,
                      "for_s": ap.CMD_FOR_S})

    def p_aim(self, st, now):
        if self.aim_key != self.t_phase:
            # a new aim: the look is chosen once, at the ball's estimated place (worked out every tick it would follow
            # the trunk's sway). The estimate is the last measurement carried by the IMU heading through turns and
            # step backs (est_now); robot 2026-11-28 e2eb: arrived at x 0.153 y 0.071 and looked straight down at the
            # toes twice (Shawn: "approach之后 球就在它左前方 结果它一直看直线")
            self.aim_key, self.aim_fixed, self.aim_from = self.t_phase, False, SETTLE_S
            est = self.est_now(st) if self.localizer is not None or self.obj is None else (self.obj["x"], self.obj["y"])
            if est is None:
                est = (self.app.est if self.app else None) or self.pick_here or SPOT
            if self.sweep_x is not None:   # a sweep look: the middle of its stretch, at the estimate's side
                est = (self.sweep_x, self.sweep_y)
            self.aim_est = (float(est[0]), float(est[1]))
            if math.hypot(*est) < NEAR_LOOK_R or self.sweep_x is not None:
                self.head = self.look_at(st, *self.aim_est)
            else:
                self.head = self.helper.aim_head(st, *est)
            self.log(f"  look at x {est[0]:.3f} y {est[1]:.3f}: head {self.head}")
        self.stand(self.head)
        self.aim_out = True
        if self.head_lowering():   # the settle (and the one correction from the joints) starts when the ramp has ended
            self.aim_from = max(self.aim_from, now - self.t_phase + AIM_RAMP_SETTLE_S)
            return
        if now - self.t_phase < self.aim_from:
            return
        if not self.aim_fixed:
            self.aim_fixed = True
            if self.fix_look(st, *self.aim_est):
                self.aim_from = now - self.t_phase + AIM_FIX_SETTLE_S
                self.log(f"  look corrected from the joints as they read: head {self.head}")
                return
        m = self.measure(st, gate=self.aim_gate, gate_m=AIM_GATE_M) if self.aim_gate else self.measure(st)
        if m is not None and (self.localizer is None or not m["cut"]):
            self.meas.append(m)
        if len(self.meas) >= AIM_N or (now - self.t_phase > self.aim_from + AIM_S and len(self.meas) >= AIM_MIN_FRAMES):
            med = {k: float(np.median([q[k] for q in self.meas])) for k in ("x", "y", "size")}
            self.obj = dict(med, t=max(q["t"] for q in self.meas), cut=any(q["cut"] for q in self.meas))
            self.keep(med["x"], med["y"], st)
            self.last_y, self.blind_ok, self.aim_gate = med["y"], False, None
            if self.sweep_x is not None:
                self.log(f"  sweep look at x {self.sweep_x:.3f} found the ball")
            self.sweep_reset()
            toe = toe_line(self.kin, st)
            self.log(f"  球：{toe_text(med['x'], med['y'], toe)}，宽 {med['size'] * 1000:.0f} mm，{len(self.meas)} 帧"
                     f"（x {med['x']:.3f} y {med['y']:.3f}，脚尖线 x {toe:.3f}）")
            self.enter("align")
        elif now - self.t_phase > self.aim_from + AIM_S:
            self.aim_gate = None
            if self.t2 and self.blind_ok and self.obj["x"] < T2_WIN_X[0] - PICK_SLACK:
                self.obj = None    # last seen already past the beak: find it again, do not bite the floor
                self.next_try("last seen past the beak")
                return
            if self.t2 and self.blind_ok:
                # the creep walked on from x <= NUDGE_FROM and the ball left the picture (it starts at 0.105): this is the pick
                # place, and another step runs it past the beak. No box: T2 gets the training hand-over, clamped to the edge
                self.log(f"  under the picture after the creep: picking, last seen x {self.obj['x']:.3f} y {self.obj['y']:.3f}")
                self.obj = {k: self.obj[k] for k in ("x", "y", "size")} | {"t": now}
                self.blind_pick = True
                self.enter("align")
                return
            if not self.t2 and (self.sweep is None or self.sweep):
                # one empty look is no finding: it shows one stretch of about 10 cm (camera_floor_view_standing) and
                # the ball is nearer or further. The sweep looks at the other stretches, from the estimate outward,
                # each with the aim's settle, head-still and measure rules; "not found" only after all of them
                if self.sweep is None:
                    self.sweep_y = self.aim_est[1]
                    self.sweep = sweep_looks(self.aim_est[0], skip_x=self.aim_est[0])
                    self.sweep_n = len(self.sweep)
                if self.sweep:
                    first = self.sweep_x is None
                    self.sweep_x, self.meas = self.sweep.pop(0), []
                    k = self.sweep_n - len(self.sweep)
                    self.enter("aim", f"not seen in the {'first look' if first else 'last sweep look'}: sweep look "
                                      f"{k} of {self.sweep_n} at x {self.sweep_x:.3f}")
                    return
            swept = self.sweep is not None
            self.sweep_reset()
            if self.pick_here is not None and self.app is None and self.here_blind:
                if getattr(self.detect, "pending", False) and now - self.t_phase < self.aim_from + AIM_S + PENDING_WAIT_S:
                    return   # a colour candidate the learned pass has not ruled on yet: keep measuring, no blind bite
                if self.meas:
                    few = {k: float(np.median([q[k] for q in self.meas])) for k in ("x", "y", "size")}
                    if not self.in_window(few["x"], few["y"]):
                        # fewer than AIM_MIN_FRAMES sightings, but none of them at the given estimate: align moves to
                        # them and measures again; a blind bite there is what fell over on 2026-11-28 (lean a5)
                        self.obj = dict(few, t=max(q["t"] for q in self.meas), cut=any(q["cut"] for q in self.meas))
                        self.log(f"  seen at x {few['x']:.3f} y {few['y']:.3f} from {len(self.meas)} frames: "
                                 "outside the pick window, no blind pick on the given estimate")
                        self.enter("align", f"seen outside the pick window at x {few['x']:.3f} y {few['y']:.3f}")
                        return
                self.obj = dict(x=float(self.pick_here[0]), y=float(self.pick_here[1]), size=DEFAULT_SIZE, t=now)
                self.log("  not seen in the whole sweep: picking on the given estimate (--pick-here)")
                self.enter("align")
                return
            # No pick on an object the camera does not show, and no step back from it either: the sweep has shown the
            # floor from behind the toes to SWEEP_FAR_X (camera_floor_view_standing), so a ball it did not find is not
            # ahead. The old branches bit the last known position (seepick_1112a try 2, 1112c both tries: Shawn
            # "为什么还在瞎试 这个时候视野里根本不可能有球") and stepped back from a ball taken to be "at the toes"
            # (e2eb_a1 and e2ec 2026-11-28: the ball was kicked away several times). A step back is made only for a ball
            # the camera measured nearer than the pick window (p_align).
            self.obj = None
            where = (f"x {LOWEST_LOOK_X[0]:.2f} to {SWEEP_FAR_X:.2f}" if swept else "the look")
            if self.backs:
                self.next_try(f"not seen after the step back, not found in the sweep ({where})")
                return
            self.next_try(f"not found in the sweep ({where})")

    def keep(self, x, y, st):
        """Remember where the ball is on the floor, with the IMU heading it was seen at."""
        self.carry = (float(x), float(y), st.get("yaw", 0.0))

    def est_now(self, st):
        """The remembered ball position in the foot frame as it stands now: turned by the IMU heading change since it
        was kept (the heading is good to about 1.5 deg on the robot; the legs' own step count is 3-4 cm off and is not
        used). A step back adds its own shift when it ends (p_back)."""
        if self.localizer is not None:
            return self.fused_position(st)
        if self.carry is None:
            return None
        return ap.rotate(self.carry[0], self.carry[1], ap.wrap(st.get("yaw", 0.0) - self.carry[2]))

    def head_read_for(self, st, x, y, neck):
        """(head pitch, head yaw or None) as the joints must READ for floor point (x, y) to sit mid picture with the
        neck reading `neck`. Yaw is None for a point within AIM_YAW_FROM_Y of straight ahead: the head stays as it is."""
        q = dict(st["q"], neck_pitch=neck)

        def off(hp, hy):
            q.update(head_pitch=float(hp), head_yaw=float(hy))
            uv = self.kin.ground_to_pixel(x, y, q, st["gb"], PIX_W, PIX_H, z=0.0)
            return None if uv is None else (uv[0] / PIX_W - 0.5, uv[1] / PIX_H - 0.5)

        def pitch_for(hy):
            best = None
            for hp in np.arange(0.5, AIM_HEAD_READ_MAX + 1e-6, 0.03):
                e = off(hp, hy)
                if e is not None and (best is None or abs(e[1]) < best[0]):
                    best = (abs(e[1]), float(hp))
            return best[1] if best else 1.06

        hp = pitch_for(0.0)
        if abs(y) <= AIM_YAW_FROM_Y:
            return hp, None
        best = None
        for hy in np.arange(-AIM_YAW_MAX, AIM_YAW_MAX + 1e-6, 0.04):
            e = off(hp, hy)
            if e is not None and (best is None or abs(e[0]) < best[0]):
                best = (abs(e[0]), float(hy))
        hy = best[1] if best else 0.0
        return pitch_for(hy), hy

    def look_at(self, st, x, y):
        """The aim's head command for floor point (x, y): neck down, head pitch (and yaw for a point off to the side)
        that put it mid picture, from the joints as they are known to read under these commands."""
        hp, hy = self.head_read_for(st, x, y, AIM_NECK_READ)
        cmd = ap.NEAR_HEAD["head_pitch"] if hp >= AIM_HEAD_READ_MAX - 0.03 else hp - AIM_HEAD_READ_OFF
        return {"neck_pitch": ap.NEAR_HEAD["neck_pitch"], "head_pitch": round(float(np.clip(cmd, 0.2, ap.NEAR_HEAD["head_pitch"])), 3),
                "head_yaw": round(hy or 0.0, 3)}

    def fix_look(self, st, x, y):
        """One correction of the aim's head command after the settle, from the joints as they read now: True when the
        point sat further than AIM_FIX_FRAC from the middle of the picture and the command was moved."""
        q = st["q"]
        uv = self.kin.ground_to_pixel(x, y, q, st["gb"], PIX_W, PIX_H, z=0.0)
        if uv is not None and abs(uv[0] / PIX_W - 0.5) <= AIM_FIX_FRAC and abs(uv[1] / PIX_H - 0.5) <= AIM_FIX_FRAC:
            return False
        hp, hy = self.head_read_for(st, x, y, q["neck_pitch"])
        old_p, old_y = self.head.get("head_pitch", q["head_pitch"]), self.head.get("head_yaw", 0.0)
        new_p = float(np.clip(old_p + hp - q["head_pitch"], 0.2, ap.NEAR_HEAD["head_pitch"]))
        new_y = old_y if hy is None else float(np.clip(old_y + hy - q["head_yaw"], -AIM_YAW_MAX, AIM_YAW_MAX))
        if abs(new_p - old_p) < 0.05 and abs(new_y - old_y) < 0.05:
            return False
        self.head = dict(self.head, head_pitch=round(new_p, 3), head_yaw=round(new_y, 3))
        return True

    def in_window(self, x, y):
        """The same window on every align move: it does not widen after MAX_ALIGN."""
        if self.direct:
            return bite_inside(x, y)
        if self.t2:
            # nearer than the window but not "too close" still picks: a creep from there walks over the ball (run 12, x 0.086 to under the beak)
            return T2_WIN_X[0] - PICK_SLACK <= x <= T2_WIN_X[1] and T2_WIN_Y[0] <= y <= T2_WIN_Y[1]
        return SPOT[0] - PICK_WIN <= x <= PICK_FAR_X and abs(y - BITE_Y) <= PICK_WIN

    def start_pick(self, now, why):
        if self.dry:
            self.finish(True, f"dry run: would pick ({why})")
            return
        self.attempts.append(dict(try_n=self.try_n, x=round(self.obj["x"], 3), y=round(self.obj["y"], 3),
                                  size=round(self.obj["size"], 3)))
        self.seen_pick, self.picked_t, self.hold_t = False, None, None
        self.send_fn(self.pick_cmd())
        self.cmd_t = now
        self.seen_elsewhere = None
        self.enter("pick", why)

    def p_align(self, st, now):
        if self.localizer is not None:
            status = self.localizer.bf.status(st["t"])
            if status["blind"] or status["uncertain"]:
                self.obj, self.meas = None, []
                self.blind_pick = False
                self.sweep_reset()
                self.enter("aim", "ball position needs a fresh camera measurement")
                return
            self.obj["x"], self.obj["y"] = self.fused_position(st)
        if self.direct:
            self.p_direct(st, now)
            return
        dx, dy = self.obj["x"] - SPOT[0], self.obj["y"] - (SPOT[1] if self.t2 else BITE_Y)
        win = PICK_WIN
        if self.blind_pick or self.in_window(self.obj["x"], self.obj["y"]):
            self.blind_pick = False
            self.start_pick(now, f"dx {dx * 100:+.1f} dy {dy * 100:+.1f} cm")
            return
        self.here_blind = False   # from here on the robot moves: the given --pick-here estimate no longer holds
        if self.goto:
            if self.align_n >= GOTO_PLANS:
                self.next_try(f"still off the spot after {GOTO_PLANS} plans (dx {dx * 100:+.1f} dy {dy * 100:+.1f} cm)")
                return
            segs = self.plan_goto(self.obj["x"], self.obj["y"])
            if self.no_back and any(k == "back" for k, _ in segs):
                self.next_try(f"too close (dx {dx * 100:+.1f} cm) and --no-back: no step back")
                return
            if not segs:
                self.next_try(f"no move planned for dx {dx * 100:+.1f} dy {dy * 100:+.1f} cm")
                return
            self.align_n += 1
            self.start_goto(st, now, segs)
            return
        if self.align_n >= MAX_ALIGN:
            self.next_try(f"still off the spot after {MAX_ALIGN} moves (dx {dx * 100:+.1f} dy {dy * 100:+.1f} cm)")
            return
        if self.obj["x"] < (T2_WIN_X[0] - PICK_SLACK if self.t2 else SPOT[0] - win):
            # walk61 walks backward (Pollen trains lin_vel_x -0.4..0.4); the robot needs BACK_VX to start stepping
            if self.no_back:
                self.next_try(f"too close (dx {dx * 100:+.1f} cm) and --no-back: no step back")
                return
            if self.backs >= BACK_BURSTS:
                self.next_try(f"still too close after {BACK_BURSTS} step backs (dx {dx * 100:+.1f} cm): no bite")
                return
            self.align_n += 1
            self.backs += 1
            self.head = dict(ap.NEAR_HEAD)
            self.enter("back", f"too close (dx {dx * 100:+.1f} cm): step back {self.backs} of {BACK_BURSTS}")
            return
        self.align_n += 1
        if self.t2:
            bearing = math.atan2(self.obj["y"] - T2_Y, self.obj["x"])
        else:   # the turn that leaves the ball at y BITE_Y, the beak's centre at the bite
            bearing = math.atan2(self.obj["y"], self.obj["x"]) - math.atan2(BITE_Y, max(self.obj["x"], SPOT[0]))
        off_side = not T2_WIN_Y[0] <= self.obj["y"] <= T2_WIN_Y[1] if self.t2 else abs(dy) > win
        if off_side and abs(bearing) >= TURN_MIN and not self.t2 and self.obj["x"] < TURN_CLEAR_X and not self.no_back:
            if self.backs >= BACK_BURSTS:
                self.next_try(f"off to the side (dy {dy * 100:+.1f} cm) and still nearer than {TURN_CLEAR_X} m after "
                              f"{BACK_BURSTS} step backs: no turn beside the ball")
                return
            self.backs += 1
            self.head = dict(ap.NEAR_HEAD)
            self.enter("back", f"off to the side (dy {dy * 100:+.1f} cm) at x {self.obj['x']:.3f}: step back "
                               f"{self.backs} of {BACK_BURSTS} before the turn")
            return
        if off_side and abs(bearing) >= TURN_MIN:
            self.turn = (1 if bearing > 0 else -1, abs(bearing), st["yaw"])
            self.enter("turning", f"bearing {math.degrees(bearing):+.0f} deg")
        else:
            self.burst_m = self.obj   # the aim measurement: if it sat cut on the bottom edge, the creep's first step hides it
            if self.head is None:   # align entered without an aim (tests, a given estimate): look at the object
                self.head = self.helper.aim_head(st, self.obj["x"], self.obj["y"])
            self.head = dict(self.head, head_yaw=0.0)   # no head yaw on the walk (approach.HEAD_YAW_WALK)
            self.enter("burst", f"dx {dx * 100:+.1f} cm")

    # --- the direct flow (--direct) ----------------------------------------------------------------------------
    def plan_direct(self, x, y):
        """The next move of the direct flow for a ball measured at (x, y): (kind, target) as plan_goto's segments, one
        command component, or None when no forward, sideways or turning move can bring it in (nearer than the region:
        this flow never steps back; aside and too near for a turn). Sideways first, forward last, as plan_goto."""
        cx, cy = bite_centre()
        if self.press and self.localizer is not None:
            return self.plan_press(x, y)
        if x < BITE_X[0]:
            return None
        if self.press:
            return self.plan_press(x, y)
        if not BITE_Y_RANGE[0] <= y <= BITE_Y_RANGE[1]:
            if abs(y - cy) <= GOTO_SIDE_MAX:
                return ("side", cy)
            return ("turn", None) if math.hypot(x, y) >= GOTO_TURN_CLEAR else None
        if x > BITE_X[1]:
            return ("fwd", max(cx, x - GOTO_MAX_M))
        return None

    def plan_press(self, x, y):
        """--press: the next press for a ball at (x, y), or None. ("turn", angle): turn in place until the ball lies at
        the bite centre's side offset (only for a ball outside the beak's span, at least TURN_MIN, and not with the
        ball nearer than GOTO_TURN_CLEAR: the toes swing). ("fwd", seconds, gap): one forward press for the gap to the
        region's centre. None: no turn possible, or the gap is under the shortest press."""
        cx, cy = bite_centre()
        r = math.hypot(x, y)
        if not BITE_Y_RANGE[0] <= y <= BITE_Y_RANGE[1]:
            turn = math.atan2(y, x) - math.asin(max(-1.0, min(1.0, cy / max(r, 1e-6))))
            if abs(turn) >= TURN_MIN:
                return ("turn", round(turn, 4)) if r >= GOTO_TURN_CLEAR else None
        if x > BITE_X[1]:
            t = press_seconds(x - cx, self.press_table)
            return None if t is None else ("fwd", t, round(x - cx, 4))
        if self.localizer is not None and 0.0 <= x < BITE_X[0] and abs(y) <= GOTO_SIDE_MAX and self.no_direct_back:
            # A stopped pass with unchanged ball geometry calls for the existing step-back/reapproach path.
            if self.unstarted_pass_at is not None and math.dist((x, y), self.unstarted_pass_at) < PRESS_LAND_TOL:
                return None
            # S3 hardly backs up. Pass to one side, then measure where a single turn should end.
            return ("past", PRESS_S[1], -GOTO_VTH_MIN if y >= 0.0 else GOTO_VTH_MIN)
        # A ball nearer than the region: no press, p_direct steps back (BACK_VX, robot-tested). The pass above left a
        # ball at the toes where it was twice on 2026-11-30 00:29 (seepick_1130-002943, 0.24 s of leg onset in 1.5 s).
        return None

    def where_text(self, x, y, toe):
        """One Chinese line: where the ball is against the bite region, both from the live toe line."""
        off = []
        if x < BITE_X[0]:
            off.append(f"太近 {(BITE_X[0] - x) * 100:.1f} cm")
        elif x > BITE_X[1]:
            off.append(f"太远 {(x - BITE_X[1]) * 100:.1f} cm")
        if y < BITE_Y_RANGE[0]:
            off.append(f"偏右 {(BITE_Y_RANGE[0] - y) * 100:.1f} cm")
        elif y > BITE_Y_RANGE[1]:
            off.append(f"偏左 {(y - BITE_Y_RANGE[1]) * 100:.1f} cm")

        def side(v):
            return f"{'左' if v >= 0 else '右'} {abs(v) * 100:.1f}"
        region = (f"脚尖前 {(BITE_X[0] - toe) * 100:.1f}–{(BITE_X[1] - toe) * 100:.1f} cm、"
                  f"{side(BITE_Y_RANGE[0])} 到 {side(BITE_Y_RANGE[1])} cm")
        return f"球在{toe_text(x, y, toe)}，{'、'.join(off) or '在区域内'}（咬合区：{region}）"

    def p_direct(self, st, now):
        """--direct: the ball measured standing is bitten at once when inside the bite region; otherwise one planned move
        toward the region's centre and a new measurement, at most DIRECT_MAX_MOVES in a try; still outside after them,
        or no move that reaches it without stepping back: the try ends without a bite. Every decision is traced with the
        measured place, the live toe line and inside/outside."""
        x, y = self.obj["x"], self.obj["y"]
        toe = toe_line(self.kin, st)
        inside = bite_inside(x, y) or self.blind_pick
        if self.walk_to:
            # Shawn 2026-11-30: walk to about the right place and bite; no fine moves near the ball (S3's shortest step
            # is about 9 cm). Near enough: bite. Otherwise step back to WALK_TO_BACK_X and walk to it again.
            inside = inside or bite_near(x, y)
            if not inside:
                line = self.where_text(x, y, toe)
                self.trace.append(dict(t=now, phase="direct", x=float(x), y=float(y), toe=float(toe), inside=False,
                                       moves=self.align_n, decision="walk again", move=None, distance_fallback=False))
                if x < WALK_TO_BACK_X and self.backs < WALK_TO_BACKS:
                    self.backs += 1
                    self.back_to = WALK_TO_BACK_X
                    self.head = dict(ap.NEAR_HEAD)
                    self.log(f"  {line}：没走到位，后退（第 {self.backs} 次）再走过去")
                    self.enter("back", f"walk-to: step back {self.backs} of {WALK_TO_BACKS} to x {WALK_TO_BACK_X}")
                    return
                self.log(f"  {line}：重新走过去")
                self.next_try(f"walk-to: not at the bite place; {line}")
                return
        seg = None if inside or self.align_n >= DIRECT_MAX_MOVES else self.plan_direct(x, y)
        distance_fallback = (self.localizer is not None and seg is None and x > BITE_X[1]
                             and BITE_Y_RANGE[0] <= y <= BITE_Y_RANGE[1])
        decision = "bite" if inside or distance_fallback else ("move" if seg else "end")
        self.trace.append(dict(t=now, phase="direct", x=float(x), y=float(y), toe=float(toe), inside=bool(inside),
                               moves=self.align_n, decision=decision, move=list(seg) if seg else None,
                               distance_fallback=distance_fallback))
        if inside or distance_fallback:
            self.blind_pick = False
            reason = "distance fallback" if distance_fallback else "inside the bite region"
            self.log(f"  {toe_text(x, y, toe)}：{'微调结束，按实测球位叼' if distance_fallback else '直接叼'}")
            self.start_pick(now, f"{reason} after {self.align_n} moves (x {x:.3f} y {y:.3f}, toe {toe:.3f})")
            return
        line = self.where_text(x, y, toe)
        if seg is None:
            why = (f"挪了 {self.align_n} 次还不在咬合区" if self.align_n >= DIRECT_MAX_MOVES
                   else "离咬合区太近，没有这么短的一步" if self.press and x > BITE_X[1]
                   else "不后退就挪不进咬合区")
            if self.backs < DIRECT_BACKS:
                # Shawn 2026-11-30: "该后退就后退，该转身就转身，该重新走就重新走". Step back until one forward press
                # (at least its shortest, PRESS_S[0]) lands the ball in the region, then measure and plan again.
                self.backs += 1
                self.align_n = 0
                self.back_to = direct_back_x(self.press_table)
                self.head = dict(ap.NEAR_HEAD)
                self.log(f"  {line}；{why}，后退重来（第 {self.backs} 次，退到球在 {self.back_to * 100:.0f} cm）")
                self.enter("back", f"direct: {why}; step back {self.backs} of {DIRECT_BACKS} to x {self.back_to:.3f}")
                return
            self.log(f"  {line}；{why}，退了 {self.backs} 次还不行，重新走过去")
            self.next_try(f"direct: {why}; {line}")
            return
        self.align_n += 1
        self.log(f"  {line}：挪第 {self.align_n} 次（{seg[0]}）")
        if self.press:
            self.start_press(st, now, seg)
            return
        self.start_goto(st, now, [seg])

    # --- presses (--press) -------------------------------------------------------------------------------------------
    def start_press(self, st, now, seg):
        x, y = self.obj["x"], self.obj["y"]
        self.head = dict(HB_HEAD)   # the walk default; raising is not ramped
        self.pr = dict(seg=seg, sub="raise", t_sub=now, ball=(x, y), yaw0=st["yaw"])
        self.keep(x, y, st)
        if seg[0] == "turn":
            what = f"turn {math.degrees(seg[1]):+.1f} deg"
        elif seg[0] == "past":
            what = f"pass to one side for up to {seg[1]:.2f} s"
        else:
            what = f"forward {seg[1]:.2f} s for a gap of {seg[2] * 100:.1f} cm"
        self.enter("press", f"ball x {x:.3f} y {y:.3f}: {what} (table: {self.press_table['source'][:40]})")

    def press_cmd(self, vx=0.0, vth=0.0, for_s=None):
        cmd = {"mode": "walk", "vx": vx, "vy": 0.0, "vtheta": vth, "head": dict(self.head)}
        if for_s is not None:
            cmd["for_s"] = round(max(0.02, for_s), 3)
        self.send_fn(cmd)

    def p_press(self, st, now):
        """One press: stand with the head at the walk default until the trunk is quiet, send the one command component
        (forward: for the planned time, the last write's for_s ends it on the brain's clock; turn: until the IMU heading
        has turned by the planned angle less PRESS_TURN_LEAD, or a time limit), stand PRESS_POST_S, then the aim
        measures standing at the place the ball should now lie."""
        p = self.pr
        kind, el = p["seg"][0], now - p["t_sub"]
        if p["sub"] == "raise":
            self.press_cmd()
            rocking = now - self.rock_t < ap.STILL_S
            if el < PRESS_HOME_S or (rocking and el < PRESS_HOME_S + PRESS_QUIET_MAX_S):
                return
            p.update(sub="move", t_sub=now, yaw0=st["yaw"], yaw=st["yaw"],
                     start_joints={key: st["q"].get(key) for key in PRESS_STEP_JOINTS},
                     started_at=None, heading_reached=False)
            el = 0.0
        if abs(ap.wrap(st["yaw"] - p.get("yaw", st["yaw"]))) <= PRESS_YAW_JUMP and st.get("ok", True):
            p["yaw"] = st["yaw"]            # the heading the press works with: the last believable reading
        if p["sub"] == "move":
            heading_change = ap.wrap(p["yaw"] - p["yaw0"])
            leg_motion = max((abs(st["q"][key] - q0) for key, q0 in p["start_joints"].items()
                              if q0 is not None and st["q"].get(key) is not None), default=0.0)
            if p["started_at"] is None and (leg_motion >= PRESS_STEP_CHANGE_RAD or
                    (kind == "turn" and abs(heading_change) >= PRESS_TURN_START_RAD)):
                p["started_at"] = now
            if kind in ("fwd", "past"):
                left = p["seg"][1] - el
                if self.localizer is not None:
                    if p["started_at"] is None:
                        left = max(0.0, PRESS_START_TIMEOUT_S - el)
                    else:
                        left = p["seg"][1] - (now - p["started_at"])
                    self.measure(st)
                    estimate = self.fused_position(st)
                    target_x = -GOTO_TURN_CLEAR if kind == "past" else self.goto_target()[0]
                    if estimate is None or estimate[0] <= target_x or self.localizer.bf.status(st["t"])["stop_and_look"]:
                        left = 0.0
                if left > 0:
                    self.press_cmd(vx=PRESS_VX, vth=p["seg"][2] if kind == "past" else 0.0,
                                   for_s=min(left, ap.CMD_FOR_S))
                    return
            else:
                turn = p["seg"][1]
                s0 = 1.0 if turn >= 0 else -1.0
                left = (turn - heading_change) * s0
                p["heading_reached"] = left <= PRESS_TURN_LEAD
                # time limit from when the trunk really started turning (Shawn 2026-11-30: judge by the turn made, not
                # the command's length; the TB walkers start turns slowly); before that PRESS_TURN_START_MAX_S
                limit_ok = (el < PRESS_TURN_START_MAX_S if p["started_at"] is None
                            else now - p["started_at"] < abs(turn) / PRESS_TURN_REAL * 1.3 + 1.0)
                if left > PRESS_TURN_LEAD and limit_ok:
                    if self.localizer is not None and (abs(turn) > ap.FACE_START or
                            el >= PRESS_START_TIMEOUT_S and s0 * heading_change < PRESS_TURN_START_RAD):
                        p["turn_boost"] = True
                    speed = PRESS_LARGE_TURN_VTH if p.get("turn_boost") else PRESS_VTH
                    self.press_cmd(vth=s0 * speed, for_s=ap.CMD_FOR_S)
                    return
            p.update(sub="post", t_sub=now, moved_s=el)
            self.press_cmd()
            return
        self.press_cmd()
        if el < PRESS_POST_S:
            return
        dyaw = ap.wrap(p.get("yaw", st["yaw"]) - p["yaw0"])
        motion_started = p["started_at"] is not None
        outcome = press_readback(kind, p["seg"][1], math.degrees(dyaw), motion_started)
        if kind == "past":
            self.unstarted_pass_at = None if motion_started else p["ball"]
        if self.localizer is not None:
            estimate = self.fused_position(st)
            bx, by = estimate if estimate is not None else p["ball"]
        else:
            bx, by = p["ball"]
            if kind == "fwd" and motion_started:
                bx -= press_distance(p["seg"][1], self.press_table)
            bx, by = ap.rotate(bx, by, dyaw)   # where the ball should lie now: only where the aim looks first
        self.carry = (float(bx), float(by), p.get("yaw", st["yaw"]))
        self.obj, self.meas = None, []
        self.sweep_reset()
        self.trace.append(dict(t=now, phase="press", kind=kind, planned=p["seg"][1], moved_s=p.get("moved_s"),
                               turned_deg=math.degrees(dyaw), ball_before=list(p["ball"]), expect=[float(bx), float(by)],
                               motion_started=motion_started, outcome=outcome,
                               heading_reached=(outcome == "heading reached") if kind == "turn" else None))
        self.log(f"  press {kind}: {outcome}; heading {math.degrees(dyaw):+.1f} deg, ball expected at x {bx:.3f} y {by:.3f}")
        if kind == "past" and motion_started and bx < 0.0 and math.hypot(bx, by) >= GOTO_TURN_CLEAR:
            self.obj = dict(x=bx, y=by)
            self.start_press(st, now, ("turn", math.atan2(by, bx)))
            return
        self.enter("aim", f"after the press ({kind})")

    # --- moves to a target pose (--goto) -----------------------------------------------------------------------
    def goto_target(self):
        if self.direct:
            return bite_centre()
        return (sum(T2_WIN_X) / 2, T2_Y) if self.t2 else (GOTO_X, BITE_Y)

    def plan_goto(self, x, y):
        """Moves that bring a ball measured at (x, y) to goto_target(), in the order they run: [(kind, target)].
        ("back", X) and ("fwd", X): step until the ball is X ahead; ("side", Y): step sideways until it is Y to the
        left; ("turn", None): turn in place until it is at the target's side offset (the angle is worked out when the
        turn starts, from the ball's place then). Back before a turn or a side step, forward last: the body never
        turns or steps sideways with the ball at its toes, and the last move walks at the ball."""
        tx, ty = self.goto_target()
        segs = []
        if abs(y - ty) > GOTO_SIDE_MAX:
            r_min = GOTO_TURN_CLEAR + GOTO_TOL
            if math.hypot(x, y) < GOTO_TURN_CLEAR:
                x = min(x + GOTO_MAX_M, math.sqrt(max(r_min ** 2 - y ** 2, 0.0)))
                segs.append(("back", x))
            segs.append(("turn", None))
            x, y = math.sqrt(max(x * x + y * y - ty * ty, 0.0)), ty
        if x < tx - GOTO_TOL:
            segs.append(("back", tx))
        if abs(y - ty) > GOTO_TOL:
            segs.append(("side", ty))
        if x > tx + GOTO_TOL:
            segs.append(("fwd", max(tx, x - GOTO_MAX_M)))
        return segs

    def start_goto(self, st, now, segs):
        x, y = self.obj["x"], self.obj["y"]
        tx, ty = self.goto_target()
        # one head pose for the whole plan, chosen so the ball ends near mid picture; no head yaw while stepping
        lx = tx + max(-GOTO_LOOK_M, min(GOTO_LOOK_M, x - tx))
        head = dict(self.look_at(st, lx, ty), head_yaw=0.0)
        self.head = head
        self.g = dict(segs=segs, i=-1, sub="settle", t_sub=now, wait=GOTO_SETTLE_S, t_prev=now, ball=(x, y),
                      v=[0.0, 0.0, 0.0], yaw_prev=st["yaw"], yaw_f=st["yaw"], seen=0, seen_t=now, done=[],
                      look=(lx, ty), fixed=False)
        self.keep(x, y, st)
        plan = ", ".join(f"{k} to {v:.3f}" if v is not None else "turn" for k, v in segs)
        self.enter("goto", f"ball x {x:.3f} y {y:.3f} -> x {tx:.3f} y {ty:.3f}: {plan}")

    def goto_cmd(self, vx=0.0, vy=0.0, vth=0.0):
        cmd = {"mode": "walk", "vx": vx, "vy": vy, "vtheta": vth, "head": dict(self.head)}
        if vx or vy or vth:
            cmd["for_s"] = ap.CMD_FOR_S
        self.g["want"] = (vx, vy, vth)
        self.send_fn(cmd)

    def p_goto(self, st, now):
        """Run the plan: each move sends one command component until the ball (steps) or the IMU heading (turn) is
        predicted to end at its target once the delivered command has decayed, then stands; the interval reached is
        written to the trace. After the last move the aim measures standing, and align picks or plans again."""
        g = self.g
        dt, g["t_prev"] = now - g["t_prev"], now
        want = g.get("want", (0.0, 0.0, 0.0))
        a = 1.0 - math.exp(-dt / GOTO_CMD_TAU)
        g["v"] = [v + a * (w - v) for v, w in zip(g["v"], want)]     # the command as walk_wired delivers it
        dyaw, g["yaw_prev"] = ap.wrap(st["yaw"] - g["yaw_prev"]), st["yaw"]
        g["yaw_f"] = ap.wrap(g["yaw_f"] + dt / (GOTO_YAW_TAU + dt) * ap.wrap(st["yaw"] - g["yaw_f"]))
        # the ball in the foot frame: shifted by the delivered step command, turned by the IMU heading
        if self.localizer is not None:
            bx, by = self.fused_position(st)
        else:
            bx, by = ap.rotate(g["ball"][0] - g["v"][0] * dt, g["ball"][1] - g["v"][1] * dt, dyaw)
        m = self.measure(st, gate=(bx, by), gate_m=GOTO_GATE_M)
        if m is not None:
            lag = max(0.0, now - m["t"])
            if self.localizer is None:
                bx += GOTO_CAM_GAIN * (m["x"] - g["v"][0] * lag - bx)
                by += GOTO_CAM_GAIN * (m["y"] - g["v"][1] * lag - by)
            else:
                bx, by = self.fused_position(st)
            g["seen"] += 1
            g["seen_t"] = now
        g["ball"] = (bx, by)
        self.keep(bx, by, st)
        if g["sub"] in ("settle", "pause"):
            self.goto_cmd()
            if now - g["t_sub"] < g["wait"]:
                return
            if g["sub"] == "settle" and not g["fixed"]:
                # the head pose is corrected once from the joints as they read, as in the aim; then it stays
                g["fixed"] = True
                if self.fix_look(st, *g["look"]):
                    self.head = dict(self.head, head_yaw=0.0)
                    g["t_sub"], g["wait"] = now, AIM_FIX_SETTLE_S
                    return
            g["i"] += 1
            if g["i"] >= len(g["segs"]):
                self.obj, self.meas = None, []
                self.sweep_reset()
                ends = "; ".join(g["done"])
                self.enter("aim", f"moves done ({ends}): ball about x {bx:.3f} y {by:.3f} from {g['seen']} frames")
                return
            kind, target = g["segs"][g["i"]]
            if kind == "turn":
                tx, ty = self.goto_target()
                r = math.hypot(bx, by)
                turn = math.atan2(by, bx) - math.asin(max(-1.0, min(1.0, ty / max(r, 1e-6))))
                g["yaw_to"], g["err0"] = ap.wrap(g["yaw_f"] + turn), turn
                g["speed"] = goto_speed(abs(turn), GOTO_VTH_MIN, GOTO_VTH)
                limit = abs(turn) / g["speed"] * 2.0 + 1.5
            else:
                g["err0"] = (by if kind == "side" else bx) - target
                g["speed"] = goto_speed(abs(g["err0"]), GOTO_V_MIN, GOTO_VY if kind == "side" else GOTO_VX)
                limit = abs(g["err0"]) / g["speed"] * 1.6 + 1.0
            g["sub"], g["t_sub"], g["limit"] = "move", now, limit
            self.trace.append(dict(t=now, phase="goto", move=g["i"], kind=kind, target=target, err0=g["err0"]))
        kind, target = g["segs"][g["i"]]
        axis = {"back": 0, "fwd": 0, "side": 1, "turn": 2}[kind]
        if kind == "turn":
            err = ap.wrap(g["yaw_to"] - g["yaw_f"])              # + : the body still has to turn left
            tol, speed, stop_at = GOTO_YAW_TOL, g["speed"], GOTO_YAW_TOL / 2
        else:
            err = (by if kind == "side" else bx) - target        # + : the body still has to move forward / left
            tol, speed, stop_at = GOTO_TOL, g["speed"], 0.0
        speed_now = g["v"][axis]
        if self.localizer is not None and kind != "turn":
            velocity = self.localizer.bf.speed()
            speed_now = velocity[axis] if velocity is not None else 0.0
        ahead = err - speed_now * GOTO_CMD_TAU
        s0 = 1.0 if g["err0"] >= 0 else -1.0
        timed = now - g["t_sub"] > g["limit"]
        # a step is never walked at a ball the camera does not show: the carried position is then only the command
        lost = kind != "turn" and now - max(g["seen_t"], g["t_sub"]) > GOTO_SIGHT_LOST_S
        if kind != "turn" and self.localizer is not None:
            lost = lost or self.localizer.bf.status(st["t"])["stop_and_look"]
        if ahead * s0 <= stop_at or timed or lost:
            shown = f"{math.degrees(ahead):+.1f} deg" if kind == "turn" else f"{ahead * 100:+.1f} cm"
            inside = abs(ahead) <= tol and not lost
            why = "time limit, " if timed else (f"ball not seen for {GOTO_SIGHT_LOST_S} s, " if lost else "")
            end = f"{kind} {why}{shown} left"
            g["done"].append(end)
            self.log(f"  move {g['i'] + 1} of {len(g['segs'])}: {end}{'' if inside else ' (outside its interval)'}")
            self.trace.append(dict(t=now, phase="goto", move=g["i"], kind=kind, left=ahead, inside=bool(inside),
                                   timed=bool(timed), lost=bool(lost), seen=g["seen"], ball=[bx, by]))
            if timed or lost:
                g["segs"] = g["segs"][:g["i"] + 1]   # the plan ends here: the aim measures standing, align plans again
            g["sub"], g["t_sub"], g["wait"] = "pause", now, GOTO_PAUSE_S
            self.goto_cmd()
            return
        self.goto_cmd(**{("vx", "vy", "vth")[axis]: s0 * speed})

    def track_head(self, m):
        """Head pitch command that keeps a sighting near the middle of the picture while the body walks (the neck and
        the trunk move under the camera): a sighting high in the picture lifts the head, one low in it lowers it."""
        if m is None or not self.head:
            return
        err = m["v"] / PIX_H - 0.5
        hp = self.head.get("head_pitch", ap.NEAR_HEAD["head_pitch"]) + TRACK_GAIN * err
        self.head = dict(self.head, head_pitch=round(max(0.35, min(ap.NEAR_HEAD["head_pitch"], hp)), 3))

    def p_back(self, st, now):
        """Step back from an object that is nearer than the pick window, the head in the lowest look so the camera
        keeps it; stop when it is measured at the pick spot or at BACK_MAX_S, then aim and measure again. A ball lost at
        the feet has no position to gate on: the first sighting is taken as it comes."""
        if self.back_yaw is None:
            self.back_yaw = st["yaw"]   # heading when the step back starts (the IMU's; the legs' own count is 3-4 cm off)
        if self.walk_to:
            self.p_back_walk_to(st, now)
            return
        m = self.measure(st, gate=(self.obj["x"], self.obj["y"]), gate_m=BACK_GATE_M) if self.obj else self.measure(st)
        if m is not None:
            self.obj = m
            self.keep(m["x"], m["y"], st)
            self.back_seen_t = now
            self.track_head(m)
        if (m is not None and m["x"] >= self.back_to) or now - self.t_phase >= BACK_MAX_S:
            why = f"object at x {m['x']:.3f}" if m is not None and m["x"] >= self.back_to else f"{BACK_MAX_S} s"
            self.back_to = SPOT[0]
            self.stand(self.head)
            self.obj, self.meas = None, []
            self.sweep_reset()
            turned = math.degrees(ap.wrap(st["yaw"] - self.back_yaw)) if self.back_yaw is not None else 0.0
            # the ball is further out by the part of the step made since it was last seen (a full step is about 4 cm:
            # robot 2026-11-28, back_t2: x 0.045 to 0.088) and turned by the heading change; the aim looks there
            e = self.est_now(st)
            if e is not None:
                moved = BACK_STEP_M * min(now - (self.back_seen_t or self.t_phase), BACK_MAX_S) / BACK_MAX_S
                self.keep(e[0] + moved, e[1], st)
                why += f", ball now about x {e[0] + moved:.3f} y {e[1]:.3f}"
            self.enter("aim", f"step back done: {why}, heading {turned:+.1f} deg")
            return
        self.send_fn({"mode": "walk", "vx": BACK_VX, "vy": 0.0, "vtheta": 0.0, "for_s": ap.CMD_FOR_S,
                      "head": {k: v for k, v in self.head.items() if k in ("head_pitch", "head_yaw", "neck_pitch")}})

    def p_back_walk_to(self, st, now):
        """--walk-to: one continuous step back (Shawn 2026-11-30: "后退也要用IMU和其他方式来估计自己和球的相对距离，退到足够
        远再重新approach。不要退了两步就又在那里找来找去"). The fused estimate (camera, IMU, command, legs) gives the
        ball's place every tick; the back ends when it is WALK_TO_BACK_X out (or WALK_TO_BACK_MAX_S), and the next try
        walks to the ball straight away with no aim or sweep in between."""
        m = self.measure(st, gate=(self.obj["x"], self.obj["y"]), gate_m=BACK_GATE_M) if self.obj else self.measure(st)
        if m is not None:
            self.obj = m
            self.keep(m["x"], m["y"], st)
            self.back_seen_t = now
            self.track_head(m)
        e = self.est_now(st)
        far = e is not None and e[0] >= self.back_to
        if far or now - self.t_phase >= WALK_TO_BACK_MAX_S:
            why = (f"ball at x {e[0]:.3f}" if far else f"{WALK_TO_BACK_MAX_S} s") + \
                  ("" if e is None else f" (fused, y {e[1]:.3f})")
            self.back_to = SPOT[0]
            self.stand(self.head)
            self.obj, self.meas = None, []
            self.sweep_reset()
            self.log(f"  后退完：{why}，重新走过去")
            self.trace.append(dict(t=now, phase="back", why=f"walk-to step back done: {why}"))
            self.next_try(f"walk-to: stepped back, {why}")
            return
        # robot 2026-11-30 13:17 (e2e_1130h): a step back with the head held down and turned (the aim's look) tipped
        # over 30 deg within 1.6 s; the walk-to back runs on the fused estimate, so the head stays at the walk default
        self.send_fn({"mode": "walk", "vx": BACK_VX, "vy": 0.0, "vtheta": 0.0, "for_s": ap.CMD_FOR_S,
                      "head": {k: v for k, v in ap.DEFAULT_HEAD.items() if k in ("head_pitch", "head_yaw", "neck_pitch")}})

    def p_turning(self, st, now):
        if now - self.t_phase < LOOK_SETTLE_S:   # head to the default pose first: it must not move during the spin (approach.walk)
            self.stand()
            return
        d, target, yaw0 = self.turn
        done = abs(ap.wrap(st["yaw"] - yaw0)) >= target - math.radians(3)
        if done or now - self.t_phase > LOOK_SETTLE_S + TURN_MAX_S:
            self.stand()
            self.obj, self.meas = None, []
            self.enter("aim", "turned" if done else "turn time limit")
            return
        self.send_fn({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": d * TURN_RATE, "for_s": ap.CMD_FOR_S})

    def p_burst(self, st, now):
        """Creep toward a too-far object with the head on it: walk while the camera still sees it beyond BURST_STOP_X;
        stop at that mark (walk61 coasts the last centimetres), when it drops under the picture, or at BURST_MAX_S; then
        aim and measure again. Robot 2026-10-30: a blind 0.6 s burst moved anything from 0 to 5 cm."""
        ref = self.burst_m or self.obj
        m = self.measure(st, gate=(ref["x"], ref["y"]))
        if m is not None:
            self.burst_m = m
            self.keep(m["x"], m["y"], st)
            self.track_head(m)
        nudge = self.t2 and self.obj["x"] <= NUDGE_FROM
        stop_x = BURST_STOP_X if self.obj["x"] > BURST_STOP_X else self.obj["x"] - BURST_INSIDE_M
        if not nudge and m is not None and m["x"] <= stop_x:
            why = f"object at x {m['x']:.3f}"
        elif m is None and self.burst_m is not None and now - self.burst_m["t"] > 0.4 and (
                self.burst_m.get("cut") or self.obj["x"] <= BURST_STOP_X or nudge):
            why = "object under the picture"   # this near a blind walk runs the object past the beak
        elif not self.t2 and now - max(self.t_phase, (self.burst_m or {}).get("t", 0.0)) > SIGHT_LOST_S:
            why = f"object not seen for {SIGHT_LOST_S} s"   # never walk at a near object the camera does not show
        elif now - self.t_phase >= (NUDGE_S if nudge else BURST_MAX_S):
            why = f"{NUDGE_S if nudge else BURST_MAX_S} s"
        else:
            vth = 0.0
            if self.t2 and self.burst_m:   # the walk veers: 0.158 y -0.004 became 0.110 y -0.040 in one creep (robot run 8)
                b = math.atan2(self.burst_m["y"] - T2_Y, self.burst_m["x"])
                vth = round(max(-ap.VTH_ARC, min(ap.VTH_ARC, ap.K_TURN * b)), 3)
            cmd = {"mode": "walk", "vx": ap.VX, "vy": 0.0, "vtheta": vth, "for_s": ap.CMD_FOR_S}
            if self.head:
                cmd["head"] = {k: v for k, v in self.head.items() if k in ("head_pitch", "head_yaw", "neck_pitch")}
            self.send_fn(cmd)
            return
        self.stand(self.head)
        # a ball that left the bottom of the walking picture keeps its last sighting: the aim looks there standing (and
        # sweeps when that look is empty; T2 picks there, below). Without it the aim fell back on the walk's stale estimate and started a new try (robot 2026-11-01, try 1 of both runs)
        if self.t2:    # the aim gates on this sighting; a detection anywhere else is not the ball
            # picking unseen only makes sense when the ball went under the picture or the timed creep ran: a creep stopped at its mark still sees it
            self.obj, self.blind_ok = dict(self.burst_m or self.obj), nudge or why == "object under the picture"
            self.last_y, self.aim_gate = self.obj["y"], (self.obj["x"], self.obj["y"])
        else:
            self.obj = dict(self.burst_m) if why == "object under the picture" and self.burst_m else None
        self.meas, self.burst_m = [], None
        self.enter("aim", f"creep done: {why}")

    def p_pick(self, st, now):
        if self.hold_s is not None and self.p_hold_on(st, now):
            return
        if st["mode"] == "seepick":
            self.seen_pick = True
        elif self.pick_late:   # the late pick has handed back: now the run ends
            self.pick_late = False
            self.finish(False, f"seeing pick did not hand back within {PICK_MAX_S} s (handed back after {now - self.t_phase:.1f} s)")
            return
        elif self.seen_pick:   # walk_wired handed back to stand61 after the rise
            self.enter("verify")
            return
        if now - self.t_phase > PICK_MAX_S:
            if st["mode"] == "seepick":
                # the pick is still running: no mode change is written into the bend or the rise; wait for the hand-back
                self.pick_late = True
                return
            self.finish(False, f"seeing pick did not hand back within {PICK_MAX_S} s (mode {st['mode']})")
            return
        if self.hb_sent:
            return   # the early hand-back is out: a pick command now would start a new pick from phase 0
        if self.handback_early and st["mode"] == "seepick" and self.hb.update(st):
            self.hb_sent = True
            pitch = duck_posture.classify(st["gb"])[1]["pitch_deg"]
            self.trace.append(dict(t=now, phase="pick", handback_early=dict(
                sp_phase=st.get("sp_phase"), jaw_deg=st.get("jaw_deg"), pitch_deg=pitch,
                rate_deg_s=round(math.degrees(st["gyro"][1]), 1))))
            self.log(f"[{now:.1f}] early hand-back: jaw {st.get('jaw_deg')} deg (empty), pitch {pitch} deg, "
                     f"phase {st.get('sp_phase')}")
            self.send_fn({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0, "head": dict(HB_HEAD)})
            return
        if (st.get("sp_phase") or 0.0) >= 0.85:
            return   # never rewrite the pick command around the hand-back
        m = self.measure(st, gate=(self.obj["x"], self.obj["y"]))
        if m is not None and not self.in_window(m["x"], m["y"]):
            # the policy was trained with the object at SPOT +-3-4 cm: a sighting outside the pick window never moves the
            # command's object (robot 2026-11-28 lean a5: a sighting moved it to x 0.0395 during the bend, the duck
            # reached for it, tilted back to 59 deg and fell). It may mean the ball is not where the bite goes: verify
            # then looks for it instead of biting the same spot again.
            self.trace.append(dict(t=now, phase="pick", ignored=[m["x"], m["y"]], why="outside the pick window"))
            self.seen_elsewhere = (m["x"], m["y"], m["t"])
            m = None
        if m is not None and not (PICK_TRACK or self.t2):
            self.trace.append(dict(t=now, phase="pick", seen=[m["x"], m["y"]], why="the pick's object stays as aimed"))
            m = None
        if m is not None:
            self.obj = m
        if m is not None or now - self.cmd_t >= CMD_PERIOD:
            self.send_fn(self.pick_cmd())
            self.cmd_t = now

    def p_hold_on(self, st, now):
        """Hold-on's end of the pick; True when it handled this step. The pick never hands back by itself here: after
        hold_s at HOLD_PHASE (or on a time-out) this writes monitor, and a mode other than seepick is a guard trip."""
        if st["mode"] == "seepick":
            self.seen_pick = True
        elif self.seen_pick:
            self.attempts[-1]["holding"] = bool(st.get("jaw_holding"))
            self.finish(False, f"hold-on ended by walk_wired (mode {st['mode']})", stop=False)
            return True
        if self.hold_t is None and (st.get("sp_phase") or 0.0) >= HOLD_PHASE - 1e-3:
            self.hold_t = now
            self.attempts[-1]["holding_at_hold"] = bool(st.get("jaw_holding"))
            self.log(f"[{now:.1f}] hold-on: phase {HOLD_PHASE}, {'holding' if st.get('jaw_holding') else 'not holding'}")
        if self.hold_t is not None and now - self.hold_t >= self.hold_s:
            rows = [self.state_at(t) for t in np.linspace(now - VERIFY_S, now, 5)]
            held = sum(bool(r and r.get("jaw_holding")) for r in rows) >= 3
            self.attempts[-1].update(holding=held, held_s=round(now - self.hold_t, 2))
            self.send_fn(MONITOR)
            self.finish(held, f"hold-on {self.hold_s} s: {'holding' if held else 'not holding'}, monitor", stop=False)
            return True
        if self.hold_t is None and now - self.t_phase > PICK_MAX_S:
            self.send_fn(MONITOR)
            self.finish(False, f"hold-on: phase {HOLD_PHASE} not reached within {PICK_MAX_S} s, monitor", stop=False)
            return True
        return self.hold_t is not None   # held: never rewrite the pick command (walk_wired keeps the last one)

    def p_verify(self, st, now):
        if now - self.t_phase < VERIFY_S:
            return
        rows = [self.state_at(t) for t in np.linspace(now - VERIFY_S, now, 5)]
        held = sum(bool(r and r.get("jaw_holding")) for r in rows) >= 3
        self.attempts[-1]["holding"] = held
        self.frame_event("result", held=held, jaw_deg=st.get("jaw_deg"))
        if held:
            self.holding_since, self.lost_since = now, None
            self.enter("hold", "the jaw holds something")
        elif getattr(self, "seen_elsewhere", None) is not None:
            # robot 2026-11-12 (seepick_1112a): the ball was in the beak, the bite knocked it 5 cm aside, the camera saw
            # it there (gated out as "another object") and the second try still bit the old spot blind. Seen away from
            # the estimate during the pick = it moved: look for it again.
            x, y, _ = self.seen_elsewhere
            self.seen_elsewhere, self.obj = None, None
            self.next_try(f"nothing between the bills after the rise; seen at x {x:.3f} y {y:.3f} during the pick")
        elif self.obj is not None and math.hypot(self.obj["x"], self.obj["y"]) < BLIND_R:
            self.retry_here("nothing between the bills after the rise")   # a miss leaves it about where it was
        else:
            self.next_try("nothing between the bills after the rise")

    def p_hold(self, st, now):
        if st.get("jaw_holding"):
            self.lost_since = None
        else:
            self.lost_since = self.lost_since or now
            if now - self.lost_since >= SLIP_S:
                self.attempts[-1]["slipped_after_s"] = round(now - self.holding_since, 2)
                # it drops in front of the beak, about at the trained spot; the aim looks there and sweeps
                self.obj = dict(x=SPOT[0], y=SPOT[1], size=self.obj["size"] if self.obj else DEFAULT_SIZE, t=now)
                self.retry_here("slipped out of the beak")
                return
        if now - self.holding_since >= HOLD_WATCH_S:
            self.finish(True, "holding", stop=False)

    p_done = p_failed = lambda self, st, now: None


FRAMES_ROOT = "~/duck-logs/pick-frames"   # one folder per run (FrameLog)
FRAMES_CAP_BYTES = 300 * 2 ** 20           # the whole pick-frames tree stays under this (oldest run folders go first)
FRAMES_RUN_BYTES = 100 * 2 ** 20           # one run writes at most this; old folders are pruned to leave room for it,
#                                            so the tree (old runs + this one) never passes FRAMES_CAP_BYTES. A 180 s
#                                            run at the camera's 10 fps and about 30 kB a picture is about 55 MB
FRAMES_JPEG_Q = 80                         # cv2 JPEG quality for the 640 x 360 BGR frames (a7z_cam publishes raw BGR)
FRAME_HEAD_KEYS = ("neck_pitch", "head_pitch", "head_yaw")


def frame_head(sc):
    """The head joints of a state, for the frames index (None when they cannot be read)."""
    try:
        return {k: (None if sc["q"].get(k) is None else float(sc["q"][k])) for k in FRAME_HEAD_KEYS}
    except Exception:  # noqa: BLE001
        return None


def prune_frames(root, cap_bytes=FRAMES_CAP_BYTES, keep=None):
    """Delete the oldest run folders directly under root (by modification time) until the tree is under cap_bytes.
    Only flat run folders are touched: each file is unlinked by its own path, then the folder; keep (a Path) is never
    deleted. Returns the list of folders removed. Never raises."""
    root = pathlib.Path(root)
    removed = []
    try:
        runs = []
        for d in root.iterdir():
            if not d.is_dir() or d.is_symlink() or (keep is not None and d == keep):
                continue
            files = [f for f in d.iterdir() if f.is_file() and not f.is_symlink()]
            runs.append((d.stat().st_mtime, d, files, sum(f.stat().st_size for f in files)))
        total = sum(r[3] for r in runs)
        for _, d, files, size in sorted(runs, key=lambda r: r[0]):
            if total < cap_bytes:
                break
            for f in files:
                f.unlink()
            d.rmdir()            # fails (and stops here) if the folder held anything else
            total -= size
            removed.append(d)
    except OSError:
        pass
    return removed


class FrameLog:
    """The pictures behind every measurement (module docstring). sighting() and event() never raise and never wait:
    a failure is counted (failed) and the pick goes on. The frame is the BGR array measure() handed to the detector;
    it is JPEG-encoded once per frame id (bytes that already are a JPEG are written as they are)."""

    def __init__(self, root=FRAMES_ROOT, stamp=None, cap_bytes=FRAMES_CAP_BYTES, run_bytes=FRAMES_RUN_BYTES,
                 quality=FRAMES_JPEG_Q):
        self.saved, self.failed, self.write_s, self.bytes = 0, 0, 0.0, 0
        run_bytes = min(run_bytes, cap_bytes)
        self.cap_bytes, self.quality = run_bytes, quality   # this run's own limit
        self.files = {}          # frame id -> file name written (one picture per frame id)
        self.by_tcap = []        # (capture time, file name): a box is filed with the picture it was found on
        self.index = None
        self.why_off = None
        self.cv2 = None
        try:   # imported here, before the run: a first import inside the loop took about 0.2 s on the Mac
            import cv2
            self.cv2 = cv2
        except Exception:  # noqa: BLE001: no encoder; JPEG bytes are still written as they are
            pass
        try:
            self.root = pathlib.Path(os.path.expanduser(str(root)))
            self.dir = self.root / (stamp or time.strftime("%Y%m%d-%H%M%S"))
            self.root.mkdir(parents=True, exist_ok=True)
            self.removed = prune_frames(self.root, cap_bytes - run_bytes + 1)
            self.dir.mkdir(exist_ok=True)
            self.index = open(self.dir / "index.jsonl", "a", buffering=1)
        except Exception as e:  # noqa: BLE001: pictures are a record, never a reason to stop the pick
            self.why_off, self.removed = f"{type(e).__name__}: {e}", []

    def _jpeg(self, frame):
        if isinstance(frame, (bytes, bytearray, memoryview)) and bytes(frame[:2]) == b"\xff\xd8":
            return bytes(frame)
        cv2 = self.cv2
        if cv2 is None:
            raise ImportError("cv2 not available to encode the frame")
        ok, buf = cv2.imencode(".jpg", np.asarray(frame), [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            raise ValueError("cv2.imencode failed")
        return buf.tobytes()

    def _save(self, kind, frame, idx, t_cap):
        """The picture of frame idx (written once) -> file name, or None (counted as failed)."""
        if idx in self.files:
            return self.files[idx]
        t0 = time.perf_counter()
        try:
            if self.index is None:
                raise OSError(f"frames folder not open ({self.why_off})")
            if frame is None:
                raise ValueError("no frame")
            data = self._jpeg(frame)
            if self.bytes + len(data) > self.cap_bytes:
                raise OSError("this run reached the frames cap")
            name = f"{kind}_{idx}.jpg"
            with open(self.dir / name, "wb") as f:
                f.write(data)
            self.bytes += len(data)
            self.saved += 1
            self.files[idx] = name
            if t_cap is not None:
                self.by_tcap.append((float(t_cap), name))
            return name
        except Exception:  # noqa: BLE001
            self.failed += 1
            return None
        finally:
            self.write_s += time.perf_counter() - t0

    def file_near(self, t, within=0.05):
        """The kept picture whose capture time is nearest t (a box's state row is within one 50 Hz tick of its frame's
        capture; frames are about 0.1 s apart), or None."""
        near = min(self.by_tcap[-100:], key=lambda c: abs(c[0] - float(t)), default=None)
        return near[1] if near is not None and abs(near[0] - float(t)) <= within else None

    def _line(self, row):
        try:
            if self.index is not None:
                s = json.dumps(row, default=float) + "\n"
                if self.bytes + len(s) > self.cap_bytes:
                    raise OSError("this run reached the frames cap")
                self.index.write(s)
                self.bytes += len(s)
        except Exception:  # noqa: BLE001
            self.failed += 1

    def sighting(self, rec, m, t):
        """One frame measure() took. rec: what measure() noted (frame, idx, t_cap, phase, head, bbox, x, y, why);
        m: its result (None: rejected)."""
        try:
            rec = dict(rec)
            frame = rec.pop("fr", None)
            name = self._save("sight", frame, rec.get("frame"), rec.get("t_cap"))
            if rec.get("box_t_cap") is not None:   # the picture the box was found on, if this run kept it
                rec["box_file"] = self.file_near(rec["box_t_cap"])
            self._line(dict(t=t, kind="sighting", file=name, accepted=m is not None, **rec))
        except Exception:  # noqa: BLE001
            self.failed += 1

    def event(self, kind, fr, t, max_age, **info):
        """The newest frame at a moment of the pick (bite sent, result decided); no wait for a new one."""
        try:
            name, row = None, dict(t=t, kind=kind, **info)
            if fr is None:
                row["why"] = "no frame"
                self.failed += 1
            else:
                frame, t_cap, idx = fr
                row.update(frame=idx, t_cap=float(t_cap), age_s=round(t - float(t_cap), 3))
                if t - float(t_cap) > max_age:
                    row["why"] = "newest frame too old"
                name = self._save(kind, frame, idx, t_cap)
            self._line(dict(row, file=name))
        except Exception:  # noqa: BLE001
            self.failed += 1

    def summary(self):
        if self.why_off:
            return f"pick frames: off ({self.why_off}); {self.failed} failed"
        ms = 1000.0 * self.write_s / max(1, self.saved + self.failed)
        gone = f"; removed {len(self.removed)} old run folders" if self.removed else ""
        return (f"pick frames: {self.saved} saved, {self.failed} failed, {self.bytes / 2 ** 20:.1f} MB, "
                f"{ms:.1f} ms per save, in {self.dir}{gone}")

    def close(self):
        try:
            if self.index is not None:
                self.index.close()
        except Exception:  # noqa: BLE001
            pass
        self.index = None


def add_frames_args(p):
    p.add_argument("--frames-dir", default=FRAMES_ROOT,
                   help="the pictures behind every measurement go to <this>/<run stamp>/ (FrameLog; the tree is kept "
                        f"under {FRAMES_CAP_BYTES // 2 ** 20} MB by deleting the oldest run folders)")
    p.add_argument("--no-frames", action="store_true", help="keep no pictures")


def frames_from_args(a, tool):
    """The FrameLog for a run (None with --no-frames); the stamp names the tool and the start time."""
    if a.no_frames:
        return None
    fl = FrameLog(a.frames_dir, stamp=f"{time.strftime('%Y%m%d-%H%M%S')}_{tool}")
    print(f"pick frames: {fl.dir}" if not fl.why_off else fl.summary(), flush=True)
    return fl


class SeeTail(ap.LogTail):
    """approach.LogTail plus the jaw and seeing-pick fields of walk_wired's log rows."""

    def poll(self):
        self.buf += self.f.read()
        *lines, self.buf = self.buf.split(b"\n")
        for ln in lines:
            try:
                row = json.loads(ln)
                s = ap.parse_state(row)
            except (ValueError, KeyError, TypeError):
                continue
            s.update(jaw_holding=bool(row.get("jaw_holding")), jaw_deg=row.get("jaw_deg"), sp_phase=row.get("sp_phase"),
                     dock_cmd=row.get("dock_cmd"))
            self.rows.append(s)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--color", default="orange", choices=sorted(COLORS))
    p.add_argument("--hsv-lo", default=None, help="override the colour table, e.g. 40,80,60")
    p.add_argument("--hsv-hi", default=None)
    p.add_argument("--colour-only", action="store_true", help="orange: the colour filter alone, no learned detector")
    p.add_argument("--detector", choices=("colour+yoloe", "yoloe"), default=os.environ.get("SEEPICK_DETECTOR", "colour+yoloe"),
                   help="orange: colour+yoloe, the colour filter proposes and the learned detector decides (default); "
                        "yoloe, the learned detector alone (about 0.74 s a frame on the A7Z), also for the standing "
                        "measurement at the feet, where its box is then taken wherever it projects")
    p.add_argument("--cmd", default="/tmp/duck_cmd.json")
    p.add_argument("--log", default=None, help="walk_wired log (default: the --log of the running walk_wired)")
    p.add_argument("--tries", type=int, default=None, help="pick tries (default 3; with --dock 2)")
    p.add_argument("--t2", action="store_true", help="pick with T2, the picture policy (seepickpix61.onnx)")
    p.add_argument("--hold-s", type=float, default=None, metavar="S",
                   help=f"hold-on (needs --t2): T2 holds at phase {HOLD_PHASE} for S s (at most {HOLD_MAX_S}), then monitor")
    p.add_argument("--policy", default=None, help="pick revision (needs --t2): walk_brain.PICK_REVISIONS name, e.g. r1")
    p.add_argument("--dock", action="store_true",
                   help="dock and kneel (dockpick.py): find the ball nearby, dock to it, kneel with revision dk and hold "
                        "--hold-s s (default 5); misses retry from where the ball went, --tries in all (default 2)")
    p.add_argument("--dock-only", action="store_true",
                   help="find the ball nearby and dock to it (dockpick.py), then stand; no kneel")
    p.add_argument("--preflight", action="store_true",
                   help="with --dock / --dock-only: print what the dock needs on this A7Z and exit (also checked on every run)")
    p.add_argument("--dry", action="store_true", help="approach, aim and align only, no pick")
    p.add_argument("--no-back", action="store_true",
                   help="never step back (a walking policy with no robot record of backward steps); too close ends the try")
    p.add_argument("--goto", action="store_true",
                   help="near-ball moves planned to a target pose with slow one-component commands (needs a walking "
                        "policy trained on them, battery-walk line N; not bw-s3-wh-2)")
    p.add_argument("--stop-near", action="store_true",
                   help="the walk to the ball goes on until the ball should rest, after the stop's coast, at NEAR_STOP "
                        "(x SPOT 0.087, y BITE_Y), steering it to BITE_Y on the way (approach.Approach stop_near); "
                        "a ball the stop's look does not show is handed to the aim and its look sweep")
    p.add_argument("--walk-to", action="store_true",
                   help="Shawn's flow of 2026-11-30: walk straight to the bite place with the fused estimate (implies "
                        "--stop-near --direct --fusion), bite when near it (bite_near), else step back to "
                        "WALK_TO_BACK_X and walk again; no presses or fine moves near the ball")
    p.add_argument("--direct", action="store_true",
                   help="bite at once when the ball measured on arrival is inside the bite region (BITE_X, BITE_Y_RANGE), "
                        "else at most two planned moves toward it, never backward (implies --goto and --no-back; meant "
                        "with --stop-near)")
    p.add_argument("--press", action="store_true",
                   help="the direct flow with the walker's own presses as its moves: a turn at 0.3 rad/s closed on the "
                        "IMU, a forward press at vx 0.25 timed from the press table, the ball measured standing after "
                        "each; the walk stops at PRESS_STOP_R (implies --direct; not with --stop-near)")
    p.add_argument("--press-table", default=None, metavar="FILE",
                   help="the forward press table: a robot_slow_moves.py --press result or {source, fwd}; --press needs "
                        "it, or --press-sim-table")
    p.add_argument("--press-sim-table", action="store_true",
                   help="--press with the simulator's press table (PRESS_TABLE_SIM), which read three robot presses low")
    p.add_argument("--observe", type=float, default=None, help="s; print detections only, no motion")
    p.add_argument("--fusion", action=argparse.BooleanOptionalAction, default=None,
                   help="share camera/IMU/leg ball localization through approach, alignment and bite "
                        "(on for autonomous fetch; opt in for a manually supplied --pick-here target)")
    p.add_argument("--max-s", type=float, default=180.0)
    p.add_argument("--pick-here", nargs=2, type=float, metavar=("X", "Y"),
                   help="m, foot frame: the object is already at the feet; skip the approach and pick there")
    p.add_argument("--track-gate", type=float, default=None, metavar="M",
                   help="override the tracking gate; 0 = never move the estimate on a sighting (sightings are traced)")
    p.add_argument("--handback-early", action="store_true",
                   help="an empty bite hands back to walk mode once the trunk is quiet after the rise (HB_*), before a "
                        "second bow; a hold keeps the brain's clock hand-back")
    p.add_argument("--no-lease", action="store_true",
                   help="write commands without the pick-test driver lease (a remote page can then write over the test)")
    p.add_argument("--trace", default=os.path.expanduser(f"~/duck-logs/seepick_{time.strftime('%m%d-%H%M%S')}.jsonl"))
    add_frames_args(p)
    a = p.parse_args()
    # pick-and-rise flows (Michael's): the dock, hold-on and pick revisions. They keep the branch's variables (ALT_*)
    alt = a.dock or a.dock_only or a.hold_s is not None or a.policy is not None
    if alt and (a.direct or a.press or a.walk_to or a.goto):
        sys.exit("--dock / --dock-only / --hold-s / --policy are the pick-and-rise flows: no --direct, --press, --walk-to or --goto")
    if alt:
        # the remote's Pick-rise side (Dock to ball) runs this over ssh and ends it with SIGTERM when the page stops it or
        # the link drops (a background job of a non-interactive shell ignores SIGINT): the same exit as Ctrl-C
        signal.signal(signal.SIGTERM, _interrupt)
    if a.fusion is None:
        a.fusion = a.pick_here is None and not alt   # pick-and-rise ran without the fusion localizer
    if (a.direct or a.press) and a.t2:
        sys.exit("--direct and --press are for the T1 pick (seepick61); T2 keeps its own window")
    if a.press and a.stop_near:
        sys.exit("--press stops the walk further out (PRESS_STOP_R); --stop-near walks the ball to the toes: choose one")
    if a.press and not a.press_table and not a.press_sim_table:
        sys.exit("--press needs --press-table FILE (robot_slow_moves.py --press writes one); --press-sim-table runs it "
                 "on the simulator's numbers, which are not the robot's")
    # --direct moves with presses: the S3 walker does not step at --goto's small commands (robot 2026-11-30 00:27:
    # vy 0.07 for 2 s moved the legs no more than standing, the ball stayed at x 0.134 y 0.070 and the try ended)
    if a.walk_to:
        a.direct, a.fusion = True, True
        a.stop_near = True
    press_moves = a.press or (a.direct and not a.t2 and not a.walk_to)
    if press_moves and not a.press_table and not a.press_sim_table:
        a.press_table = PRESS_TABLE_S3
    press_table = load_press_table(a.press_table) if a.press_table else None
    import orange_target
    from duck_kin import DuckKin
    lo, hi = (ALT_COLORS if alt else COLORS)[a.color]   # pick-and-rise keeps the orange it ran with (ALT_COLORS)
    lo = tuple(int(v) for v in a.hsv_lo.split(",")) if a.hsv_lo else lo
    hi = tuple(int(v) for v in a.hsv_hi.split(",")) if a.hsv_hi else hi
    detect = lambda f, accept=None: orange_target.detect(f, lo, hi, ap.MIN_AREA, accept=accept)  # noqa: E731
    if a.color == "orange" and a.detector == "yoloe":   # the learned detector alone, as the walk to the ball uses it
        detect = ap.make_detector("yoloe", lo, hi, threads=2, period0=ap.YOLOE_PERIOD0)
        print(f"detector: the learned detector alone ({detect.learned.model}, conf {detect.learned.conf})")
    elif a.color == "orange" and not a.colour_only:   # the ball: the colour filter proposes, the learned detector decides
        import ball_detect
        import functools
        detect = ball_detect.BallDetect(lo, hi, ap.MIN_AREA,
                                        learned=functools.partial(ball_detect.learned_target.detect, threads=2))
        print(f"detector: colour filter confirmed by the learned detector ({ball_detect.learned_target.MODEL})")
    log_path = a.log or ap.find_log()
    if not log_path:
        sys.exit("no walk_wired log found: start the brain from the app first")
    if a.dock or a.dock_only:
        import dockpick
        checks = dockpick.preflight(log_path)
        for ok, line in checks:
            print(f"{'ok  ' if ok else 'FAIL'} {line}", flush=True)
        bad = [line for ok, line in checks if not ok]
        if bad or a.preflight:
            print(json.dumps(dict(ok=not bad, why=bad[0] if bad else "preflight passed")))
            return
    kin = DuckKin()
    tail = SeeTail(log_path)
    cam = ap.ShmCamera()
    raw_send = ap.send_file(a.cmd)
    lease = pick_lease.PickLease(a.cmd, log=lambda s: print(s, flush=True))
    send = raw_send if a.no_lease else lease.guard(raw_send)   # every command goes out under the pick-test lease
    frames = frames_from_args(a, "seepick")
    if a.dock or a.dock_only:   # pick-and-rise (Michael): the ball dock, dockpick.py
        import dockpick
        ctl = dockpick.DockPick(kin, cam.latest, tail.latest, tail.at, send, detect,
                                tries=a.tries or (dockpick.DOCK_ONLY_TRIES if a.dock_only else 2),
                                hold_s=a.hold_s if a.hold_s is not None else 5.0, log=lambda s: print(s, flush=True),
                                dock_only=a.dock_only)
    else:
        ctl = SeePick(kin, cam.latest, tail.latest, tail.at, send, detect, tries=a.tries or 3, dry=a.dry, t2=a.t2,
                      no_back=a.no_back, goto=a.goto, direct=a.direct, handback_early=a.handback_early,
                      press=press_moves, press_table=press_table, frames=frames, fusion=a.fusion,
                      pick_here=tuple(a.pick_here) if a.pick_here else None, track_gate=a.track_gate,
                      hold_s=a.hold_s, policy=a.policy,
                      make_approach=lambda: press_stop(ap.Approach(kin, cam.latest, tail.latest, tail.at, ctl.send_fn, detect,
                                                                   log=lambda s: print("  approach " + s, flush=True),
                                                                   fusion=a.fusion, **near_stop_kw(a.stop_near)), a.press),
                      log=lambda s: print(s, flush=True))
        ctl.walk_to = a.walk_to
        ctl.alt_flow = alt
    if a.press:
        print(f"press table: {ctl.press_table['source']}: {ctl.press_table['fwd']}; walk stops at {PRESS_STOP_R} m", flush=True)
    print(ap.estimate_line(a.fusion), flush=True)
    print(f"log {log_path}, colour {a.color} HSV {lo}..{hi}, tries {ctl.tries}"
          f"{', dock only' if a.dock_only else ', dock and kneel' if a.dock else ''}{', dry run' if a.dry else ''}", flush=True)
    try:
        if a.observe is not None:
            end = time.time() + a.observe
            while time.time() < end:
                st = tail.latest()
                m = ctl.measure(st) if st else None
                print(f"{time.strftime('%H:%M:%S')} " + (f"x {m['x']:.3f} y {m['y']:.3f} width {m['size'] * 1000:.0f} mm"
                                                         if m else "not seen"), flush=True)
                time.sleep(0.3)
            return
        end = time.time() + a.max_s
        with (contextlib.nullcontext() if a.no_lease else lease):   # released on every exit, SIGTERM/SIGHUP included
            if alt:   # the lease exits on SIGTERM without a stop; pick-and-rise writes its own (monitor during a kneel)
                signal.signal(signal.SIGTERM, _interrupt)
            while ctl.phase not in ("done", "failed"):
                if time.time() > end and ctl.time_limit(f"time limit {a.max_s} s"):
                    break
                ctl.step()
                time.sleep(0.05)
    except KeyboardInterrupt:
        if lease.lost is not None:   # a page's Stop or Torque off came first: writing here would undo it
            print(f"interrupted: {lease.lost} holds the control lease, nothing written")
        elif a.dock or a.dock_only:   # pick-and-rise: the dock's own stop (monitor during its kneel)
            raw_send(ctl.stop_cmd())
            print(f"interrupted: {ctl.stop_cmd()['mode']} written")
        elif a.hold_s is not None:    # pick-and-rise hold-on: hold the pose, never stand61 while bent over
            raw_send(MONITOR)
            print("interrupted: monitor written (hold the pose)")
        else:
            raw_send({"mode": "walk", "vx": 0.0, "vy": 0.0, "vtheta": 0.0})
            print("interrupted: walk at zero command written (walk mode, zero command)")
    except pick_lease.LeaseLost as e:
        print(f"stopped: {e}")   # the page's Stop / Torque off / Take over stays in force; nothing more is written
    finally:
        cam.close()
        if frames is not None:
            frames.close()
            print(frames.summary(), flush=True)
    os.makedirs(os.path.dirname(a.trace), exist_ok=True)
    with open(a.trace, "w") as f:
        for row in ctl.trace:
            f.write(json.dumps(row) + "\n")
        f.write(json.dumps(dict(result=ctl.result)) + "\n")
    print(json.dumps(ctl.result))
    print(f"trace {a.trace}")


if __name__ == "__main__":
    main()
