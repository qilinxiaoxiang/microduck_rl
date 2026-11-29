#!/usr/bin/env bash
# round 8 (2026-11-28): slippery floors. rcn030 (round 7 rcn_l30 @ 1499, RCSNR13, cap 0.30) fell after 13-17 of 20
# bursts at floor mu 0.2 in the robot's brain sim, b2 after none, and it fell forward after stopping on Ryan's wooden
# floor. The step task never saw foot-floor friction below 0.6; RCSNR13-Slip draws it in [0.2, 1.3], all else equal.
# Fresh from walk61 at cap 0.30 (rcn030's recipe) and 0.45, plus rcn030 itself warm-started at 0.30. L1 0.3, trim 6.
# Each finished run: model_750 and the last exported, then floor_eval.py, diag_suite.py and noise_eval.py.
cd /home/linok/Downloads/microduck_rl-dock
P=${P:-3}
ITERS=${ITERS:-1500}
OUT=logs/walk_step/r8
mkdir -p "$OUT" cmu/step/results/round8 cmu/step/models/round8
WARM=rcn030src_r7
mkdir -p logs/rsl_rl/walk_step_r8/$WARM
cp -n logs/rsl_rl/walk_step_r7/2026-11-23_17-05-44_rcn_l30/model_1499.pt logs/rsl_rl/walk_step_r8/$WARM/

JOBS=(rcs_l30:RCSNR13-Slip:0.30 rcs_l45:RCSNR13-Slip:0.45 rcs_w30:RCSNR13-Slip:0.30:warm)

job() {
  IFS=: read -r name tag lam warm <<< "$1"
  task=Mjlab-WalkStep-$tag-FromWalk61-MicroDuck-CMU-Current
  args=(--env.scene.num-envs 2048 --agent.max_iterations "$ITERS" --agent.actor.cap "$lam" --agent.actor.l1 0.3
        --agent.actor.base-trim-deg 6 --agent.experiment-name walk_step_r8 --agent.run-name "$name"
        --agent.logger tensorboard)
  env=()
  if [ -n "$warm" ]; then
    env=(MICRODUCK_WARM_START=1)
    args+=(--agent.resume True --agent.load-run "$WARM" --agent.load-checkpoint model_1499.pt)
  fi
  echo "$(date +%H:%M) start $name ($task, lambda $lam ${warm:+warm})"
  env "${env[@]}" uv run --no-sync train "$task" "${args[@]}" > "$OUT/$name.log" 2>&1
  echo "$(date +%H:%M) trained $name exit $?"
  R=$(ls -d logs/rsl_rl/walk_step_r8/*_"$name" | tail -1)
  last=$(ls "$R"/model_*.pt | sed 's/.*model_\([0-9]*\).pt/\1/' | sort -n | tail -1)
  specs=()
  for it in 750 "$last"; do
    [ -f "$R/model_$it.pt" ] || continue
    onnx=cmu/step/models/round8/${name}_$it.onnx
    timeout 300 uv run --no-sync python scripts/export.py "$task" --checkpoint-file "$R/model_$it.pt" --onnx-file "$onnx" \
      > "$OUT/${name}_export_$it.log" 2>&1 && specs+=(--policy "${name}_$it=$onnx")
  done
  uv run --no-sync --with pyserial python cmu/step/floor_eval.py "${specs[@]}" --workers 6 \
    --out "cmu/step/results/round8/floor_$name.json" > "$OUT/${name}_floor.log" 2>&1
  uv run --no-sync --with pyserial python cmu/step/diag_suite.py "${specs[@]}" --both-slots --stand-s 0 \
    --out "cmu/step/results/round8/diag_$name.json" > "$OUT/${name}_diag.log" 2>&1
  uv run --no-sync --with pyserial python cmu/step/noise_eval.py "${specs[@]}" --both-slots --workers 6 \
    --conditions clean,sn1_train,sn2_stress,sn3_beyond,worst_sn2,floor_bare \
    --out "cmu/step/results/round8/noise_$name.json" > "$OUT/${name}_eval.log" 2>&1
  echo "$(date +%H:%M) evaluated $name exit $?"
}

for j in "${JOBS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do sleep 20; done
  job "$j" &
  sleep 30
done
wait
echo "R8 DONE $(date)"
