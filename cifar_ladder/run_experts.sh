#!/usr/bin/env bash
# Time-routed experts compile of all 12 ViT-B/16 blocks (2026-12-10; compile_flow.TimeExpertFlowNet, COMPILE_EXPERTS=E).
# F(x, t) = 12 (Expert_e(x, t) - x) with e = group of block floor(12 t): E experts (one ViT block + adaLN each) for E
# contiguous block groups chosen by a DP on the blocks' symmetry-invariant similarity, each initialized from its group's
# medoid block. 12 Euler steps = 12 block evaluations = the ViT's FLOPs for every E; E = 12 is the ViT at initialization.
# Loss "ours" (flow matching + 12-state rollout + 0.1 KL to the ViT's logits; no labels), rollout terms ramped in from
# step 0; Adam, epoch 0 at 1e-5, then cosine from DIR_LR_PEAK (default 1e-4) to 1e-6; selection on held-out accuracy at
# 12 Euler steps; the untrained merged field is the log's epoch -1 entry.
#   bash run_experts.sh <cifar10|cifar100> <E> [epochs]     # inside tmux "pnt"; tag ode_exp<E>
#   variants (12-10): EXP_LOSS=ours_ce (+0.3 CE on labels), COMPILE_EXPERT_INTERP=1 (weights interpolated in t, F
#   continuous in t), EXP_TAG=<tag> to name them (e.g. ode_exp4ce, ode_exp4i)
#   12-11 step-consistency fine-tunes: DIR_INIT=<trained field> COMPILE_ROLL_MULTI=12,24 (rollouts at 12 and 24 Euler
#   steps, see compile_director.py) COMPILE_ROLLOUT_START=-1000 (rollout terms at full weight from step 0) DIR_LR_PEAK=3e-5
# then colaflow_pilots/straight_eval.py (Euler, 12/24/48/96 steps, test set) -> colaflow_pilots/results/experts_<tag>_<ladder>.json.
# Checkpoints in /data/trinhpn/uq_ckpt/<ladder>, logs in /data/trinhpn/uq_logs/<ladder>. Prints EXPERTS_<ladder>_E<E>_DONE.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export LADDER=${1:?usage: run_experts.sh cifar10|cifar100 E [epochs]}
E=${2:?usage: run_experts.sh cifar10|cifar100 E [epochs]}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True COMPILE_FROM=0 COMPILE_DEPTH=1 COMPILE_ADAPTER_RANK=0
export COMPILE_DATA=train COMPILE_INIT="" DIR_CKPT_DIR=/data/trinhpn/uq_ckpt/$LADDER COMPILE_EXPERTS=$E
export COMPILE_ROLLOUT_START=${COMPILE_ROLLOUT_START:-0} DIR_SCHED=cosine DIR_LR_PEAK=${DIR_LR_PEAK:-1e-4} DIR_EPOCHS=${3:-30}
export DIR_MICRO=${DIR_MICRO:-128}   # one micro-batch per step (same update; fewer, larger kernels on a shared GPU)
LOGS=/data/trinhpn/uq_logs/$LADDER
mkdir -p "$LOGS" "$DIR_CKPT_DIR"
cd "$HERE"
# 12-10 ~17:20 UTC (the user: "nội suy cho nó liền mạch"): weight interpolation in t is the default from now on;
# COMPILE_EXPERT_INTERP=0 gives the hard-routed field (tags ode_exp<E>, the first runs).
export COMPILE_EXPERT_INTERP=${COMPILE_EXPERT_INTERP:-1}
if [ "$COMPILE_EXPERT_INTERP" = 1 ]; then TAG=${EXP_TAG:-ode_exp${E}i}; else TAG=${EXP_TAG:-ode_exp$E}; fi
LOSS=${EXP_LOSS:-ours}
# queued invocations listed in .experts_skip ("<ladder> <E> <epochs>" per line) exit at once (replaced by other runs)
# (EXP_NO_SKIP=1 runs it anyway: used when a skipped run is moved to another lane)
if [ "${EXP_NO_SKIP:-0}" != 1 ] && grep -qx "$LADDER $E ${3:-30}" "$HERE/.experts_skip" 2>/dev/null; then echo "skipped: $LADDER E=$E ${3:-30} epochs"; exit 0; fi

retry_gpu() {   # retry_gpu <log name> <command...>   (resumes from the state file after an OOM)
  local name=$1; shift
  for attempt in $(seq 1 300); do
    echo "[$(date +%H:%M:%S)] $LADDER $name attempt $attempt" | tee -a "$LOGS/$name.log"
    NUM_THREADS=8 "$@" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$LOGS/$name.log"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then echo "[$(date +%H:%M:%S)] $LADDER $name OK"; return 0; fi
    if tail -n 40 "$LOGS/$name.log" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
      echo "[$(date +%H:%M:%S)] $name: GPU memory busy, retrying in 120 s"; sleep 120
    else
      echo "[$(date +%H:%M:%S)] $name FAILED (rc=$rc), see $LOGS/$name.log"; return 1
    fi
  done
  return 1
}

ok=1
if [ "${EXP_ONLY_LAST:-0}" != 1 ]; then
  retry_gpu "train_$TAG" env COMPILE_TAG=$TAG DIR_LOSS=$LOSS "$PY" compile_director.py train || ok=0
  retry_gpu "eval_experts_$TAG" env STRAIGHT_INTEGRATOR=euler STRAIGHT_OUT=experts_$TAG STRAIGHT_STEPS=12,24,48,96 \
    "$PY" ../colaflow_pilots/straight_eval.py $TAG || ok=0
fi
# E = 12 starts at the ViT itself, so held-out selection can return the untrained field: also evaluate the last epoch
# (<tag>_last_flownet.pt -> experts_<tag>_last_<ladder>.json). EXP_EVAL_LAST=1 does it for any E; EXP_ONLY_LAST=1 runs
# only this eval (for a finished run).
if [ "$E" = 12 ] || [ "${EXP_EVAL_LAST:-0}" = 1 ] || [ "${EXP_ONLY_LAST:-0}" = 1 ]; then
  retry_gpu "eval_experts_${TAG}_last" env STRAIGHT_INTEGRATOR=euler STRAIGHT_OUT=experts_${TAG}_last \
    STRAIGHT_STEPS=12,24,48,96 "$PY" ../colaflow_pilots/straight_eval.py "${TAG}_last" || ok=0
fi
if [ $ok = 1 ]; then echo "EXPERTS_${LADDER}_${TAG}_DONE"; else echo "EXPERTS_${LADDER}_${TAG}_FAILED"; fi
