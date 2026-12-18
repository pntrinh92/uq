#!/usr/bin/env bash
# Step-refinement test (12/24/48/96 Euler steps) of the expert runs launched before run_experts.sh had it (2026-12-10):
# CIFAR-10 ode_exp6 / ode_exp4 and CIFAR-100 ode_exp6 (their own eval is 12 steps only), ImageNet ode_exp6 / ode_exp4
# (compile_flow.py final is 12 steps only). Waits for each run's own final evaluation, then runs
# colaflow_pilots/straight_eval.py -> colaflow_pilots/results/experts_<tag>_<ladder>.json (acc, NLL, ECE, agreement).
# Later expert runs get the same evaluation from run_experts.sh itself.   bash eval_experts_steps.sh   # tmux "pnt"
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True COMPILE_DEPTH=1 STRAIGHT_INTEGRATOR=euler STRAIGHT_STEPS=12,24,48,96
L=/data/trinhpn/uq_logs
R=$HERE/../imagenet_ladder/results
# ladder tag gpu ready-test
PENDING=(
  "cifar10 ode_exp6 6 grep -q STRAIGHT_EVAL_DONE $L/cifar10/eval_experts_e6.log"
  "cifar10 ode_exp4 6 grep -q STRAIGHT_EVAL_DONE $L/cifar10/eval_experts_e4.log"
  "cifar100 ode_exp6 4 grep -q STRAIGHT_EVAL_DONE $L/cifar100/eval_experts_e6.log"
  "imagenet ode_exp6 4 test -f $R/compile_final_ode_exp6.json"
  "imagenet ode_exp4 4 test -f $R/compile_final_ode_exp4.json"
)
while [ ${#PENDING[@]} -gt 0 ]; do
  LEFT=()
  for spec in "${PENDING[@]}"; do
    read -r ladder tag gpu test <<<"$spec"
    if eval "$test" 2>/dev/null; then
      for attempt in $(seq 1 100); do
        echo "[$(date +%H:%M:%S)] $ladder $tag steps eval attempt $attempt" | tee -a "$L/$ladder/eval_steps_$tag.log"
        LADDER=$ladder GPU_PREFER=$gpu STRAIGHT_OUT=experts_$tag NUM_THREADS=8 "$PY" "$HERE/../colaflow_pilots/straight_eval.py" $tag \
          2>&1 | grep --line-buffered -v -i warn | tee -a "$L/$ladder/eval_steps_$tag.log"
        tail -n 3 "$L/$ladder/eval_steps_$tag.log" | grep -q STRAIGHT_EVAL_DONE && break
        if tail -n 40 "$L/$ladder/eval_steps_$tag.log" | grep -qE "OutOfMemoryError|no GPU with|out of memory"; then
          sleep 120
        else
          echo "$ladder $tag steps eval FAILED"; break
        fi
      done
    else
      LEFT+=("$spec")
    fi
  done
  PENDING=("${LEFT[@]+"${LEFT[@]}"}")
  [ ${#PENDING[@]} -gt 0 ] && sleep 120
done
echo "EXPERT_STEPS_EVAL_DONE"
