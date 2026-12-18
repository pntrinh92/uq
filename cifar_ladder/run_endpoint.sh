#!/usr/bin/env bash
# Endpoint-only compile ablation (2026-12-05): bash run_endpoint.sh <ours_end|ours_fmend>   (inside tmux "pnt")
# CIFAR-10, all 12 blocks, DIRECTOR recipe exactly as run_director.sh (100 epochs, best held-out checkpoint); only the
# loss differs from ode_dset_ourloss (see compile_director.py). Checkpoints on /data (/ephemeral is full).
# Train only; evaluate with colaflow_pilots/endpoint_eval.py. Prints ENDPOINT_<loss>_DONE / _FAILED.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True COMPILE_FROM=0 COMPILE_DEPTH=6 COMPILE_ADAPTER_RANK=0
export COMPILE_DATA=train COMPILE_INIT="" COMPILE_LAM_KL=0.1 COMPILE_ROLLOUT_START=1000 LADDER=cifar10
export DIR_CKPT_DIR=/data/trinhpn/uq_ckpt/cifar10
LOSS=${1:?usage: run_endpoint.sh ours_end|ours_fmend}
case $LOSS in ours_end) TAG=ode_dset_end ;; ours_fmend) TAG=ode_dset_fmend ;; *) echo "unknown loss $LOSS"; exit 1 ;; esac
export DIR_LOSS=$LOSS COMPILE_TAG=$TAG
mkdir -p "$DIR_CKPT_DIR"
LOG=/ephemeral/trinhpn_uq/logs/cifar10/train_$TAG.log
cd "$HERE"
for attempt in $(seq 1 300); do
  echo "[$(date +%H:%M:%S)] $TAG attempt $attempt" | tee -a "$LOG"
  NUM_THREADS=8 "$PY" compile_director.py train 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then echo "ENDPOINT_${LOSS}_DONE" | tee -a "$LOG"; exit 0; fi
  if tail -n 40 "$LOG" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
    echo "[$(date +%H:%M:%S)] GPU memory busy, retrying in 120 s" | tee -a "$LOG"; sleep 120
  else echo "ENDPOINT_${LOSS}_FAILED (rc=$rc)" | tee -a "$LOG"; exit 1; fi
done
