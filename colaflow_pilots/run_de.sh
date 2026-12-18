#!/usr/bin/env bash
# Deep-ensemble members (2026-12-04): bash run_de.sh <cifar10|cifar100> <seed> [<seed> ...]   (inside tmux "pnt")
# Log: /ephemeral/trinhpn_uq/logs/cifar10/colaflow_de_<ladder>_s<first>.log; prints DE_<ladder>_s<seed>_OK / _FAILED.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
LADDER=${1:?usage: run_de.sh <ladder> <seeds...>}; shift
FIRST=${1:?seed}
export LADDER TMPDIR=/ephemeral/trinhpn_uq/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 GPU_ALLOW_SHARED=1
LOG=/ephemeral/trinhpn_uq/logs/cifar10/colaflow_de_${LADDER}_s${FIRST}.log
for SEED in "$@"; do
  ok=0
  for attempt in $(seq 1 40); do
    echo "[$(date +%H:%M:%S)] de $LADDER s$SEED attempt $attempt" | tee -a "$LOG"
    "$PY" "$HERE/de_member.py" "$SEED" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then ok=1; break; fi
    if tail -n 40 "$LOG" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
      echo "[$(date +%H:%M:%S)] GPU memory busy, retrying in 120 s" | tee -a "$LOG"; sleep 120
    else break; fi
  done
  if [ "$ok" -eq 1 ]; then echo "DE_${LADDER}_s${SEED}_OK" | tee -a "$LOG"; else echo "DE_${LADDER}_s${SEED}_FAILED" | tee -a "$LOG"; fi
done
