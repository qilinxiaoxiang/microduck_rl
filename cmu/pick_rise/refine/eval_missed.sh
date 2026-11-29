#!/usr/bin/env bash
# 2026-11-29: S3 checkpoints queue_rj.sh skipped (it looked for 1798/2298/2798; saves are every 250) and rjb_s3,
# which stopped at 2700 on a NaN in the critic obs (last save model_2500).
cd /home/linok/Downloads/microduck_rl-dock
eval "$(sed -n '/^OUT=/,/^EXP=/p;/^ev() {/,/^}/p' cmu/pick_rise/refine/queue_rj.sh)"
L=logs/rsl_rl/kneel_rj
T=MicroDuck-CMU-Current
(ev rj_s3_2250 Mjlab-KneelFull-RJ-RCSNR13-$T $L/2026-11-29_02-33-10_rj_s3/model_2250.pt
 ev rj_s3_2750 Mjlab-KneelFull-RJ-RCSNR13-$T $L/2026-11-29_02-33-10_rj_s3/model_2750.pt) &
(ev rjb_s3_2000 Mjlab-KneelFull-RJB-RCSNR13-$T $L/2026-11-29_02-52-47_rjb_s3/model_2000.pt
 ev rjb_s3_2500 Mjlab-KneelFull-RJB-RCSNR13-$T $L/2026-11-29_02-52-47_rjb_s3/model_2500.pt) &
wait
echo "MISSED DONE $(date)"
