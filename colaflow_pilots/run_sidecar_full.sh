#!/usr/bin/env bash
# Sidecar full-set GLM pass (2026-12-04) with OOM retry. Log: /ephemeral/trinhpn_uq/logs/cifar10/colaflow_sidecar_full.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export LADDER=cifar10 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=/ephemeral/trinhpn_uq/logs/cifar10/colaflow_sidecar_full.log
cd "$HERE"
for attempt in $(seq 1 60); do
  echo "[$(date +%H:%M:%S)] sidecar_full attempt $attempt" | tee -a "$LOG"
  NUM_THREADS=8 "$PY" sidecar_full.py 2>&1 | grep --line-buffered -v -i warn | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then echo "PILOT_sidecar_full_DONE"; exit 0; fi
  if tail -n 40 "$LOG" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
    echo "[$(date +%H:%M:%S)] GPU memory busy, retrying in 120 s" | tee -a "$LOG"; sleep 120
  else echo "PILOT_sidecar_full_FAILED (rc=$rc)"; exit 1; fi
done
