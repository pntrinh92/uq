#!/usr/bin/env bash
# CIFAR-100 per-block ViT KFAC Laplace (vit_laplace_c100.py, 2026-12-04) with OOM retry. Log: /ephemeral/trinhpn_uq/logs/cifar10/colaflow_vk100.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=/ephemeral/trinhpn_uq/logs/cifar10/colaflow_vk100.log
cd "$HERE"
for attempt in $(seq 1 60); do
  echo "[$(date +%H:%M:%S)] vk100 attempt $attempt" | tee -a "$LOG"
  NUM_THREADS=16 "$PY" vit_laplace_c100.py 2>&1 | grep --line-buffered -v -i warn | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then echo "PILOT_vk100_DONE" | tee -a "$LOG"; exit 0; fi
  if tail -n 40 "$LOG" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
    echo "[$(date +%H:%M:%S)] GPU memory busy, retrying in 120 s" | tee -a "$LOG"; sleep 120
  else echo "PILOT_vk100_FAILED (rc=$rc)" | tee -a "$LOG"; exit 1; fi
done
