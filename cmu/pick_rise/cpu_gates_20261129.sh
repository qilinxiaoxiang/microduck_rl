#!/usr/bin/env bash
# 2026-11-29: the CPU-only part of the evals while the GPU is lent out. robot_kneel_check on the S3 checkpoints
# queue_rj.sh skipped, and X1's walk gate (floor_eval + noise_eval, rcn030 beside) for round 8's rcs_l30 @1499.
# kr_eval / e2e (GPU) wait.
cd /home/linok/Downloads/microduck_rl-dock
RF=cmu/pick_rise/refine
PY="uv run --no-sync --with pyserial --with opencv-python-headless python"
RCN=cmu/step/models/rcn030_w918.onnx
WALK=cmu/step/models/round8/rcs_l30_1499.onnx
G=cmu/pick_rise/results/gates/rcs_l30_1499
mkdir -p $G
(for n in rj_s3_2250 rj_s3_2750 rjb_s3_2000 rjb_s3_2500; do
  $PY $RF/robot_kneel_check.py --kneel $RF/models/$n.onnx --n 40 --jobs 8 --out $RF/results/robot_kneel_$n.json \
    > $RF/results/robot_kneel_$n.log 2>&1
  echo "$(date +%H:%M) $n $(grep ROBOT_KNEEL $RF/results/robot_kneel_$n.log | grep -o '"held.*')"
done) &
($PY cmu/step/floor_eval.py --policy "rcn030=$RCN" --policy "rcs_l30_1499=$WALK" --workers 8 --out $G/x1_floor.json \
   > $G/x1_floor.log 2>&1
 echo "$(date +%H:%M) x1 floor done"
 $PY cmu/step/noise_eval.py --policy "rcn030=$RCN" --policy "rcs_l30_1499=$WALK" --both-slots --workers 8 \
   --conditions clean,sn1_train,sn2_stress,sn3_beyond,worst_sn2,floor_bare --out $G/x1_noise.json > $G/x1_noise.log 2>&1
 echo "$(date +%H:%M) x1 noise done") &
wait
echo "CPU DONE $(date)"
