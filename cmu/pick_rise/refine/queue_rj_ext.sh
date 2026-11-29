#!/usr/bin/env bash
# rj extended (2026-11-29): rj_s3 ended at 2997 with robot_kneel_check held 0.39 of 200 at 2750 and 0.315 at 2997,
# below the lead's 0.50; rjb (the bite term) never led and is dropped. Same recipe as queue_rj.sh S3
# (KneelFull-RJ-RCSNR13, fixed lr 3e-5, entropy 0, 4096 envs), resumed from model_2997 (a plain resume: same task,
# so the iteration and curricula carry on). ITERS more iterations; a NaN crash (rjb's fate) resumes from the last
# save, up to 2 times. Then every save from 3000 on: export, robot_kneel_check with 200 draws (CPU), and kr_eval +
# e2e on the RJ-RC twin for the best one.
# Waits until the GPU has had no compute process for 10 minutes (it is lent to another project).
cd /home/linok/Downloads/microduck_rl-dock
OUT=cmu/pick_rise/refine
MOD=$OUT/models
EXP=kneel_rj
TASK=Mjlab-KneelFull-RJ-RCSNR13-MicroDuck-CMU-Current
ITERS=${ITERS:-1500}
PY="uv run --no-sync --with pyserial --with opencv-python-headless python"

free=${SKIP_WAIT:+10}; free=${free:-0}   # SKIP_WAIT=1: the user said the GPU is free
while [ $free -lt 10 ]; do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then free=$((free + 1)); else free=0; fi
  sleep 60
done
echo "$(date +%H:%M) GPU free"

run=${RUN:-2026-11-29_02-33-10_rj_s3} ck=${CK:-model_2997.pt}   # RUN/CK: resume a stopped rj_s4
left=$((2997 + ITERS - ${CK_IT:-2997}))
for try in 0 1 2; do
  echo "$(date +%H:%M) start rj_s4 try $try ($left iterations from $run/$ck)"
  uv run --no-sync train $TASK --env.scene.num-envs 4096 --agent.max-iterations $left \
    --agent.algorithm.learning-rate 3e-5 --agent.algorithm.schedule fixed --agent.algorithm.entropy-coef 0.0 \
    --agent.experiment-name $EXP --agent.logger tensorboard --agent.resume True --agent.load-run "$run" \
    --agent.load-checkpoint "$ck" --agent.run-name rj_s4 > $OUT/rj_s4_try$try.log 2>&1
  rc=$?
  R=$(ls -d logs/rsl_rl/$EXP/*_rj_s4 | tail -1)
  last=$(ls "$R"/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\).pt/\1/' | sort -n | tail -1)
  echo "$(date +%H:%M) trained rj_s4 try $try exit $rc, last model_$last"
  [ $rc -eq 0 ] && break
  [ -n "$last" ] || break
  left=$((2997 + ITERS - last)); run=$(basename "$R"); ck=model_$last.pt
done

best= bh=-1
for f in $(ls logs/rsl_rl/$EXP/*_rj_s4/model_*.pt | sort -V); do
  it=$(basename $f .pt | sed 's/model_//'); n=rj_s4_$it o=$MOD/$n.onnx
  [ -f $o ] || CUDA_VISIBLE_DEVICES="" timeout 600 uv run --no-sync python scripts/export.py $TASK --checkpoint-file $f \
    --onnx-file $o > $OUT/${n}_export.log 2>&1 || { echo "$(date +%H:%M) export failed $n"; continue; }
  $PY $OUT/robot_kneel_check.py --kneel $o --n 200 --jobs 18 --out $OUT/results/robot_kneel200_$n.json \
    > $OUT/results/robot_kneel200_$n.log 2>&1
  line=$(grep ROBOT_KNEEL $OUT/results/robot_kneel200_$n.log)
  echo "$(date +%H:%M) $n $(echo "$line" | grep -o '"held.*')"
  h=$(echo "$line" | grep -o '"held": [0-9.]*' | cut -d' ' -f2)
  [ -n "$h" ] && awk "BEGIN{exit !($h > $bh)}" && { bh=$h; best=$n; }
done
echo "$(date +%H:%M) best $best held $bh"
o=$MOD/$best.onnx
uv run --no-sync python cmu/kneel/kr_eval.py --onnx $o --ball-only --num-envs 512 --grid \
  --task Mjlab-KneelRise-DockFitC-Ball-RJ-RC-MicroDuck-CMU-Current --cases w1,w5,w3_lat55 \
  --out $OUT/results/$best/RJ-RC.json > $OUT/results/${best}_RJ-RC.log 2>&1
uv run --no-sync python $OUT/e2e.py --task Mjlab-KneelRise-DockFitC-Ball-RJ-RC-MicroDuck-CMU-Current --kneel $o \
  --num-envs 2048 --seed 23 --kneel-grid $OUT/results/$best/RJ-RC.json --out $OUT/results/e2e_${best}_RJ-RC.json \
  > $OUT/results/e2e_${best}_RJ-RC.log 2>&1
echo "$(date +%H:%M) $best kr_eval: $(tail -n 2 $OUT/results/${best}_RJ-RC.log | head -1 | cut -c1-90)"
echo "RJ_EXT DONE $(date)"
