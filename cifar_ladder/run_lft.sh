#!/usr/bin/env bash
# Latent Flow Transformer (Wu et al., arXiv 2505.14513) compile of all 12 ViT-B/16 blocks (2026-12-07), ported from the
# unofficial github itz-sayak/Latent-Flow-Transformer into compile_director.py (DIR_LOSS=lft_fw|lft_hybrid).
# Goal (the user's): accuracy comparable to the ViT at comparable FLOPs. Field: 2 DiT blocks; LFT_K = 3 midpoint steps
# (training on a random sorted time grid, evaluation on the uniform one) = 3 x 2 x 2 = 12 block evaluations ~ the ViT.
# Same DIRECTOR recipe as ode_dset_* / ode_straight0 (100 epochs, batch 128, Adam, warm-up + cosine, peak 1e-3), no
# labels; selection on held-out accuracy at 3 midpoint steps.
#   bash run_lft.sh <cifar10|cifar100> <fw|hybrid>     # inside tmux "pnt"
#     fw      ode_lft_fw      Flow Walking only (their Alg. 2)
#     hybrid  ode_lft_hybrid  Flow Walking + 0.1 x straight flow matching (their Eq. 9)
# then colaflow_pilots/straight_eval.py (midpoint, 1/2/3/6 steps) -> results/lft_<ladder>.json.
# Checkpoints in /data/trinhpn/uq_ckpt/<ladder>, logs in /data/trinhpn/uq_logs/<ladder>. Prints LFT_<ladder>_<arm>_DONE.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export LADDER=${1:?usage: run_lft.sh cifar10|cifar100 fw|hybrid}
ARM=${2:?usage: run_lft.sh cifar10|cifar100 fw|hybrid}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True COMPILE_FROM=0 COMPILE_DEPTH=2 COMPILE_ADAPTER_RANK=0
export COMPILE_DATA=train COMPILE_INIT="" DIR_CKPT_DIR=/data/trinhpn/uq_ckpt/$LADDER LFT_K=3 LFT_ALPHA=0.1
LOGS=/data/trinhpn/uq_logs/$LADDER
mkdir -p "$LOGS" "$DIR_CKPT_DIR"
cd "$HERE"
case $ARM in fw) LOSS=lft_fw ;; hybrid) LOSS=lft_hybrid ;; *) echo "unknown arm $ARM"; exit 2 ;; esac
TAG=ode_lft_$ARM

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
retry_gpu "train_$TAG" env COMPILE_TAG=$TAG DIR_LOSS=$LOSS "$PY" compile_director.py train || ok=0
retry_gpu "eval_lft_$ARM" env STRAIGHT_INTEGRATOR=midpoint STRAIGHT_OUT=lft STRAIGHT_STEPS=1,2,3,6 \
  "$PY" ../colaflow_pilots/straight_eval.py ode_lft_fw ode_lft_hybrid || ok=0
if [ $ok = 1 ]; then echo "LFT_${LADDER}_${ARM}_DONE"; else echo "LFT_${LADDER}_${ARM}_FAILED"; fi
