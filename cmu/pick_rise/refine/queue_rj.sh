#!/usr/bin/env bash
# The kneel retrained with the robot's jaw (2026-11-28, JAW-RETRAIN-PLAN.md). Start: fa_s4 @ 5796 (the demo kneel),
# its critic kept, fixed lr 3e-5, entropy 0. Conditions by stages as fa, each resuming the last checkpoint:
#   S1  KneelFull-<ARM>-SN1      iterations    0-499   (MICRODUCK_WARM_START: curricula and the iteration restart at 0)
#   S2  KneelFull-<ARM>-RC       iterations  500-1298
#   S3  KneelFull-<ARM>-RCSNR13  iterations 1299-2997
# Arms: rj (the reward as it is) and rjb (+ the deep-bite term). Verified before training: frozen fa_s4 holds 0.109 in
# the RJ twin (0.553 with the training mouth; 0 of 34 through the robot's code), jaw at phase 0.40 +0.24 rad (robot
# code +0.21). Evals per checkpoint: kr_eval on the RJ twins (SN1, RC), e2e on both, robot_kneel_check (40 draws).
cd /home/linok/Downloads/microduck_rl-dock
OUT=cmu/pick_rise/refine
MOD=$OUT/models
EXP=kneel_rj
mkdir -p logs/rsl_rl/$EXP/fa_s4_src $OUT/results
cp -n logs/rsl_rl/kneel_full/2026-11-27_22-46-56_fa_s4/model_5796.pt logs/rsl_rl/$EXP/fa_s4_src/

ev() {   # name task checkpoint|onnx
  local name=$1 task=$2 ck=$3 o=$MOD/$1.onnx
  [ "${ck##*.}" = onnx ] && o=$ck
  [ -f "$o" ] || timeout 300 uv run --no-sync python scripts/export.py "$task" --checkpoint-file "$ck" --onnx-file "$o" \
    > $OUT/${name}_export.log 2>&1 || { echo "$(date +%H:%M) export failed $name"; return; }
  for c in SN1 RC; do
    uv run --no-sync python cmu/kneel/kr_eval.py --onnx "$o" --ball-only --num-envs 512 --grid \
      --task "Mjlab-KneelRise-DockFitC-Ball-RJ-$c-MicroDuck-CMU-Current" --cases w1,w5,w3_lat55 \
      --out "$OUT/results/$name/RJ-$c.json" > "$OUT/results/${name}_RJ-$c.log" 2>&1
  done
  for c in RC SN1; do
    uv run --no-sync python $OUT/e2e.py --task Mjlab-KneelRise-DockFitC-Ball-RJ-$c-MicroDuck-CMU-Current --kneel "$o" \
      --num-envs 2048 --seed 23 --kneel-grid $OUT/results/$name/RJ-RC.json --out $OUT/results/e2e_${name}_RJ-$c.json \
      > $OUT/results/e2e_${name}_RJ-$c.log 2>&1
  done
  uv run --no-sync --with pyserial --with opencv-python-headless python $OUT/robot_kneel_check.py --kneel "$o" --n 40 \
    --jobs 8 --out $OUT/results/robot_kneel_$name.json > $OUT/results/robot_kneel_$name.log 2>&1
  echo "$(date +%H:%M) evaluated $name: $(grep ROBOT_KNEEL $OUT/results/robot_kneel_$name.log)"
}

stage() {   # arm stage task iters load-run load-ckpt [warm]
  local arm=$1 st=$2 task=$3 iters=$4 run=$5 ck=$6 warm=${7:-0} name=${1}_$2
  echo "$(date +%H:%M) start $name ($task, $iters iterations, from $run/$ck)"
  MICRODUCK_WARM_START=$warm uv run --no-sync train $task --env.scene.num-envs 4096 --agent.max-iterations $iters \
    --agent.algorithm.learning-rate 3e-5 --agent.algorithm.schedule fixed --agent.algorithm.entropy-coef 0.0 \
    --agent.experiment-name $EXP --agent.logger tensorboard --agent.resume True --agent.load-run "$run" \
    --agent.load-checkpoint "$ck" --agent.run-name $name > $OUT/$name.log 2>&1
  local rc=$?
  R=$(ls -d logs/rsl_rl/$EXP/*_$name | tail -1)
  last=$(ls "$R"/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\).pt/\1/' | sort -n | tail -1)
  echo "$(date +%H:%M) trained $name exit $rc, last model_$last"
  [ $rc -eq 0 ] && [ -n "$last" ]
}

arm() {   # arm tag (RJ | RJB)
  local a=$1 t=$2
  stage $a s1 Mjlab-KneelFull-$t-SN1-MicroDuck-CMU-Current 500 fa_s4_src model_5796.pt 1 || return
  R1=$(basename $R); L1=$last
  ev ${a}_s1_$L1 Mjlab-KneelFull-$t-SN1-MicroDuck-CMU-Current logs/rsl_rl/$EXP/$R1/model_$L1.pt &
  stage $a s2 Mjlab-KneelFull-$t-RC-MicroDuck-CMU-Current 800 $R1 model_$L1.pt || return
  R2=$(basename $R); L2=$last
  ev ${a}_s2_$L2 Mjlab-KneelFull-$t-RC-MicroDuck-CMU-Current logs/rsl_rl/$EXP/$R2/model_$L2.pt &
  stage $a s3 Mjlab-KneelFull-$t-RCSNR13-MicroDuck-CMU-Current 1700 $R2 model_$L2.pt || return
  R3=$R
  for it in 1798 2298 2798 $last; do
    [ -f "$R3/model_$it.pt" ] && ev ${a}_s3_$it Mjlab-KneelFull-$t-RCSNR13-MicroDuck-CMU-Current $R3/model_$it.pt
  done
  wait
}

# ARMS="rj rjb" (default) or one arm; BASE=0 skips the fa_s4 baseline; WAIT_FOR="<pattern>" holds until no process
# matches it (the GPU was full with round 8's walkers on 2026-11-28: rjb's first start ran out of memory)
while [ -n "$WAIT_FOR" ] && pgrep -f "$WAIT_FOR" > /dev/null; do sleep 60; done
[ "${BASE:-1}" = 1 ] && ev base_fa_s4_5796 Mjlab-KneelFull-RJ-RC-MicroDuck-CMU-Current $MOD/fa_s4_5796.onnx &
for a in ${ARMS:-rj rjb}; do
  arm $a $(echo $a | tr a-z A-Z) &
  sleep 60
done
wait
echo "RJ DONE $(date)"
