#!/usr/bin/env bash
# Per-block covariances of the ViT 12-block fc2 KFAC Laplace (2026-12-04, VL_PER_BLOCK=1) with OOM retry. Log: /ephemeral/trinhpn_uq/logs/cifar10/colaflow_vit_kfac_blocks.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export VL_PER_BLOCK=1 LADDER=cifar10 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=/ephemeral/trinhpn_uq/logs/cifar10/colaflow_vit_kfac_blocks.log
cd "$HERE"
for attempt in $(seq 1 60); do
  echo "[$(date +%H:%M:%S)] vit_kfac attempt $attempt" | tee -a "$LOG"
  NUM_THREADS=8 "$PY" vit_laplace_full.py 2>&1 | grep --line-buffered -v -i warn | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then echo "PILOT_vit_kfac_blocks_DONE"; exit 0; fi
  if tail -n 40 "$LOG" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
    echo "[$(date +%H:%M:%S)] GPU memory busy, retrying in 120 s" | tee -a "$LOG"; sleep 120
  else echo "PILOT_vit_kfac_blocks_FAILED (rc=$rc)"; exit 1; fi
done
