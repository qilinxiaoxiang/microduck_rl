# Fetch test: find the ball, walk to it, pick it up

This page is the whole procedure. Hand it to your Claude Code or ChatGPT with the repo and it can update the duck and
run the test. Code: `cmu/mac/` (copied from Shawn's tree, 2026-11-30). Models: `cmu/whole/sets/bw-tb2a1-s3fwd/models/`.

## What the duck can do now

- **S3** (file `walkfwd61.onnx`): walks forward steadily. On carpet vx 0.25 gives about 0.12 to 0.13 m/s. It cannot
  walk backward.
- **TB2** (file `walk61.onnx`): turns left and right, and backs up fast (vx -0.4 gives about 0.19 m/s on carpet).
  Forward is also fast (about 0.25 m/s) and cannot be slowed: smaller commands make it stand still.
- **Pickup** (file `seepick61.onnx`): bites the ball when the ball sits 7.8 to 9.8 cm in front of the feet and 0 to 5 cm
  left of the centre line (1.2 cm tolerance).
- The brain uses S3 for forward commands and TB2 for turns and backing up. It switches only after 0.6 s at zero command.

## The fetch, step by step

1. **Search:** standing, the head takes 16 looks in front, far to near (head up, then neck down, centre and +-0.4 rad
   to each side). Only when all 16 are empty does the body turn, then it looks again.
2. **Approach:** S3 walks toward the ball in short bursts. The ball position is a fusion of the IMU and leg odometry
   (both 50 Hz) and the camera (YOLOE, one detection every 0.74 s), so the duck knows where the ball is between frames.
3. **Line up:** TB2 turns in place to face it, and backs up if it came too close.
4. **Bite:** with the ball inside the bite window, the pickup model bites. Outside it, the duck backs up to 25 cm and
   walks in again.
5. **Go home:** walks back to the start and faces the owner.

## Before you start

- Battery lasts about 1 hour; charging takes about 1 hour. Plan two test sessions in 3 hours.
- Floor: Hunt Library 4th floor carpet. A new floor changes the speeds; see `cmu/mac/FIELD-CALIBRATION.md`.
- Network: ask Shawn for the duck's address. Below, `DUCK_IP` stands for it; user `radxa`.
- Use the orange 12 mm ball. Clear the floor of other orange things.

## Run it

1. Power on. The duck wakes lying on its side; put it on its feet in stand mode (phone remote or Shawn).
2. Check the models on the duck. `walkfwd61.onnx` must start with `fae3bfae`:
   `ssh radxa@DUCK_IP 'sha256sum ~/duck-policy/walkfwd61.onnx ~/duck-policy/walk61.onnx ~/duck-policy/seepick61.onnx'`
   If not, put this set on: `python3 cmu/deploy/deploy_policy.py use --name bw-tb2a1-s3fwd --restart`.
3. Update the fetch code on the duck. Copy only these files, and diff first (the duck's copies can be older):
   `approach.py seepick.py ball_fusion.py fetch_home.py duck_posture.py pick_lease.py`
   from `cmu/mac/` to `radxa@DUCK_IP:~/rt/microduck-sim/guide/firmware/mac/`.
   Never copy `walk_brain.py` or `walk_wired.py`: the duck runs its own patched brain.
4. Put the ball 40 to 60 cm in front of the duck, anywhere in view.
5. Run the fetch on the duck:
   ```
   cd ~/rt/microduck-sim/guide/firmware/mac
   PY=/home/radxa/.venvs/duck-policy/bin/python
   $PY fetch_home.py --mark-start
   $PY fetch_home.py --track --max-s 600 > /tmp/track.out 2>&1 &
   $PY seepick.py --color orange --detector yoloe --walk-to --handback-early --tries 6
   $PY fetch_home.py --go-home --max-s 60
   ```
6. To stop: Ctrl-C, then send a zero command. Never parse logs on the duck: copy them to your laptop
   (`scp radxa@DUCK_IP:~/duck-logs/...`).

## What to watch and write down, each try

- Did it look at the near floor before turning?
- Where did it stop, in cm from the ball (overshoot or short)?
- Did it stumble or fall, and doing what (forward, turn, back, head down)?
- Bite: held, missed, or ball kicked?

## Known problems (fixes are in this code, not yet tested on the duck)

- Brain loses IMU data while the detector runs; a 64 ms gap made it fall during a back step. Fix to test:
  `cmu/mac/BRAIN-PRIORITY.md` (brain on its own core).
- Lowering the head to the neck limit made S3 step by itself and kick the ball.
- Old position estimate dropped real leg steps and overshot by 20 to 30 cm; the new fusion trusts the legs (2 cm in
  replay of the 2026-11-30 runs).


## Optional camera detector comparison

The live Fetch procedure above uses the team's YOLOE-11s `learned_target.onnx` with the `small orange ball` prompt and a confidence threshold of 0.10. Use these four ONNX exports to compare detectors on saved camera frames.

| Detector | ONNX file | Offline confidence | Static mAP50–95 | Correct walk frames / 277 | Unmatched walk boxes |
| --- | --- | ---: | ---: | ---: | ---: |
| Original YOLOE-11s | `original_yoloe_11s.onnx` | 0.25 | 54.26% | 277 | 15 |
| YOLOE-11s fine-tuned on domain-randomized images | `dr_yoloe.onnx` | 0.85 | 59.68% | 276 | 18 |
| YOLO11n distilled from the fine-tuned teacher | `student_dr_teacher.onnx` | 0.95 | 54.92% | 273 | 13 |
| YOLO11n distilled from the original teacher | `student_original_teacher.onnx` | 0.85 | 52.39% | 269 | 4 |

Static AP uses 240 independently rendered MuJoCo test images. The walk results use 598 saved frames from 40 simulated Walk61 runs. The ball center was in view in 277 frames. The thresholds in the table apply to these offline comparisons.

All four exports accept 640 × 384 inputs and use the fixed class `small orange ball`. The adapter pads each 640 × 360 camera image and returns boxes in original-image coordinates. The [Fetch camera detector pre-release](https://github.com/qilinxiaoxiang/microduck_rl/releases/tag/fetch-yoloe-20261130) contains the ONNX files and SHA-256 manifest.

From the repository root, using a Python environment with ONNX Runtime, NumPy and OpenCV, set the model path and threshold from the table.

```sh
python3 cmu/mac/learned_target.py head_camera.jpg \
  --model ./original_yoloe_11s.onnx --prompts 'small orange ball' \
  --conf 0.25 --threads 2 --out boxed.jpg
```

### Try a selected detector on the duck

Download and unpack `fetch-yoloe-onnx-20261130.zip` from the pre-release. Use Step 3 to put the updated `seepick.py` on the duck. From your laptop, copy the one ONNX file you want to try. This example uses the student trained by the DR teacher.

```sh
ssh radxa@DUCK_IP 'mkdir -p ~/duck-vision'
scp student_dr_teacher.onnx radxa@DUCK_IP:duck-vision/
```

In the Radxa SSH session, use `--observe` to see detections for 15 seconds without moving. Set `MODEL` and `CONF` from the table for a different variant.

```sh
cd ~/rt/microduck-sim/guide/firmware/mac
PY=/home/radxa/.venvs/duck-policy/bin/python
MODEL="$HOME/duck-vision/student_dr_teacher.onnx"
CONF=0.95
"$PY" seepick.py --color orange --detector yoloe --observe 15 \
  --detector-model "$MODEL" --detector-conf "$CONF"
```

For the full Fetch test, append `--detector-model "$MODEL" --detector-conf "$CONF"` to the `seepick.py` command in Step 5. Omit both flags to use the team detector and its default threshold.

## Goal

A single video: say the duck's name, it finds the ball, brings it back.
