#!/usr/bin/env bash
# Time-routed experts compile of all 12 ViT-B/16 blocks on ImageNet-1k (2026-12-10; see compile_flow.TimeExpertFlowNet
# and cifar_ladder/run_experts.sh). E experts (one ViT block + adaLN each) for E contiguous block groups (DP on the
# blocks' symmetry-invariant similarity), each initialized from its group's medoid block; 12 Euler steps = the ViT's
# FLOPs for every E. compile_flow.py train on the full train set (1.28M x0 caches), loss as ode_full (flow matching +
# 12-state rollout + 0.1 KL to the ViT; no labels), rollout terms on from step 0, AdamW lr 1e-4 (500-step warm-up,
# cosine), 32 flow-matching + 64 rollout images per step (rollout checkpointed, rollout images drawn at random; the
# ode_full run always rolled out the largest pool indices). Compare: ode_full (shared 6-block field, 6x FLOPs)
# 43.1 acc / 45.3 agree on the 10k test images.
#   bash run_experts_imagenet.sh <E> [steps (30000)]     # inside tmux "pnt"; tag ode_exp<E>i (interp) or ode_exp<E>
# 12-10 ~17:30 UTC: weight interpolation in t (COMPILE_EXPERT_INTERP=1, F continuous in t) is the default; the first two
# runs (ode_exp6, ode_exp4) are hard-routed. After `final`, colaflow_pilots/straight_eval.py scores the 40k test images
# at 12/24/48/96 Euler steps (acc, NLL, ECE, agreement) -> colaflow_pilots/results/experts_<tag>_imagenet.json.
# (12-10 night: COMPILE_INIT, COMPILE_LR and COMPILE_SNAPSHOTS can be overridden, e.g. for a fine-tune from a
# finished field; COMPILE_ROLL_MULTI=12,24 passes through to compile_flow.py.)
# Snapshots at 10k and 20k steps; every snapshot and the final field are scored by `compile_flow.py final`
# (results/compile_final_ode_exp<E>[_stepN].json). Logs in /data/trinhpn/uq_logs/imagenet.
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
E=${1:?usage: run_experts_imagenet.sh E [steps]}
STEPS=${2:-30000}
export COMPILE_EXPERT_INTERP=${COMPILE_EXPERT_INTERP:-1}
if [ "$COMPILE_EXPERT_INTERP" = 1 ]; then TAG=${EXP_TAG:-ode_exp${E}i}; else TAG=${EXP_TAG:-ode_exp$E}; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=$E
export COMPILE_TAG=$TAG COMPILE_INIT=${COMPILE_INIT:-} COMPILE_ADAPTER_RANK=0 COMPILE_DATA=train,train2,train3a,train3b,train3c
export COMPILE_LR=${COMPILE_LR:-1e-4} COMPILE_ROLLOUT_START=0 COMPILE_LAM_KL=0.1 COMPILE_LAM_CE=0 COMPILE_ROLL_BATCH=64
export COMPILE_ROLL_CKPT=1 COMPILE_SNAPSHOTS=${COMPILE_SNAPSHOTS-10000,20000} COMPILE_MIN_FREE_MB=${COMPILE_MIN_FREE_MB:-8000}
LOGS=/data/trinhpn/uq_logs/imagenet
CK=/ephemeral/trinhpn_uq/ckpt
mkdir -p "$LOGS"

retry_gpu() {   # retry_gpu <log name> <command...>   (resumes from the state file after an OOM)
  local name=$1; shift
  for attempt in $(seq 1 300); do
    echo "[$(date +%H:%M:%S)] $name attempt $attempt" | tee -a "$LOGS/$name.log"
    NUM_THREADS=8 "$@" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$LOGS/$name.log"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then echo "[$(date +%H:%M:%S)] $name OK"; return 0; fi
    if tail -n 40 "$LOGS/$name.log" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
      echo "[$(date +%H:%M:%S)] $name: GPU memory busy, retrying in 120 s"; sleep 120
    else
      echo "[$(date +%H:%M:%S)] $name FAILED (rc=$rc), see $LOGS/$name.log"; return 1
    fi
  done
  return 1
}

ok=1
retry_gpu "train_$TAG" $PY compile_flow.py train $STEPS || ok=0
unset COMPILE_MIN_FREE_MB
for st in 10000 20000; do
  [ -f $CK/${TAG}_step${st}_flownet.pt ] && COMPILE_EVAL_CKPT=$CK/${TAG}_step${st}_flownet.pt \
    retry_gpu "final_${TAG}_$st" $PY compile_flow.py final
done
[ $ok = 1 ] && { retry_gpu "final_$TAG" $PY compile_flow.py final || ok=0; }
[ $ok = 1 ] && { COMPILE_DEPTH=1 STRAIGHT_INTEGRATOR=euler STRAIGHT_STEPS=12,24,48,96 STRAIGHT_OUT=experts_$TAG \
  retry_gpu "eval_steps_$TAG" $PY ../colaflow_pilots/straight_eval.py $TAG || ok=0; }
if [ $ok = 1 ]; then echo "EXPERTS_imagenet_${TAG}_DONE"; else echo "EXPERTS_imagenet_${TAG}_FAILED"; fi
