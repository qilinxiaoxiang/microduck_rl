#!/usr/bin/env bash
# The sim gates of EXPERIMENTS-20261128.md for one walker and one kneel, SIM ONLY:
#   cmu/pick_rise/gates_20261128.sh WALK.onnx KNEEL.onnx [out-dir]
# X1 floor_eval + noise_eval (walker against rcn030), X2 robot_kneel_check (kneel on rcn030) and e2e on the RJ twin,
# X3 robot_kneel_check with the walker in stand61 and e2e with both. Results in out-dir (default results/gates/<names>).
set -u
cd /home/linok/Downloads/microduck_rl-dock
WALK=$1 KNEEL=$2
W=$(basename "$WALK" .onnx) K=$(basename "$KNEEL" .onnx)
OUT=${3:-cmu/pick_rise/results/gates/${W}__${K}}
RCN=cmu/step/models/rcn030_w918.onnx
RF=cmu/pick_rise/refine
mkdir -p "$OUT"
PY="uv run --no-sync --with pyserial --with opencv-python-headless python"
$PY cmu/step/floor_eval.py --policy "rcn030=$RCN" --policy "$W=$WALK" --workers 8 --out "$OUT/x1_floor.json" > "$OUT/x1_floor.log" 2>&1
$PY cmu/step/noise_eval.py --policy "rcn030=$RCN" --policy "$W=$WALK" --both-slots --workers 8 \
  --conditions clean,sn1_train,sn2_stress,sn3_beyond,worst_sn2,floor_bare --out "$OUT/x1_noise.json" > "$OUT/x1_noise.log" 2>&1
$PY $RF/robot_kneel_check.py --kneel "$KNEEL" --n 40 --jobs 8 --out "$OUT/x2_robot_kneel.json" > "$OUT/x2_robot_kneel.log" 2>&1
uv run --no-sync python cmu/kneel/kr_eval.py --onnx "$KNEEL" --ball-only --num-envs 512 --grid \
  --task Mjlab-KneelRise-DockFitC-Ball-RJ-RC-MicroDuck-CMU-Current --cases w1,w5,w3_lat55 --out "$OUT/kneel_grid_RJ-RC.json" \
  > "$OUT/kneel_grid.log" 2>&1
uv run --no-sync python $RF/e2e.py --task Mjlab-KneelRise-DockFitC-Ball-RJ-RC-MicroDuck-CMU-Current --kneel "$KNEEL" \
  --num-envs 2048 --seed 23 --kneel-grid "$OUT/kneel_grid_RJ-RC.json" --out "$OUT/x2_e2e_rcn030.json" > "$OUT/x2_e2e.log" 2>&1
$PY $RF/robot_kneel_check.py --kneel "$KNEEL" --walk "$WALK" --n 40 --jobs 8 --out "$OUT/x3_robot_kneel.json" \
  > "$OUT/x3_robot_kneel.log" 2>&1
uv run --no-sync python $RF/e2e.py --task Mjlab-KneelRise-DockFitC-Ball-RJ-RC-MicroDuck-CMU-Current --kneel "$KNEEL" \
  --walk "$WALK" --num-envs 2048 --seed 23 --kneel-grid "$OUT/kneel_grid_RJ-RC.json" --out "$OUT/x3_e2e.json" \
  > "$OUT/x3_e2e.log" 2>&1
grep -h "ROBOT_KNEEL" "$OUT"/x2_robot_kneel.log "$OUT"/x3_robot_kneel.log
echo "gates done: $OUT"
