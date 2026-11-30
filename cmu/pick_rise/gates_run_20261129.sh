#!/usr/bin/env bash
# 2026-11-29: the full sim gates for the X1 / X2 / X3 pair (rcs_l30 @ 1499, rj_s4 @ 4496) at the new kneel window,
# then worst_sn2 with 50 seeds a duration (200 runs a policy) to settle X1's 25-against-24 of 40.
cd /home/linok/Downloads/microduck_rl-dock
W=cmu/step/models/round8/rcs_l30_1499.onnx K=cmu/pick_rise/refine/models/rj_s4_4496.onnx
cmu/pick_rise/gates_20261128.sh $W $K
G=cmu/pick_rise/results/gates/rcs_l30_1499__rj_s4_4496
uv run --no-sync --with pyserial python cmu/step/noise_eval.py --policy rcn030=cmu/step/models/rcn030_w918.onnx \
  --policy rcs_l30_1499=$W --both-slots --workers 20 --conditions worst_sn2 --seeds 50 --out $G/x1_worst_sn2_s50.json \
  > $G/x1_worst_sn2_s50.log 2>&1
echo "GATES DONE $(date)"
