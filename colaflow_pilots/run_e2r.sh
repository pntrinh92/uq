#!/usr/bin/env bash
# E2 (2026-12-04): coherent Laplace on DIRECTOR's checkpoints, one dataset, several seeds in sequence, OOM retry.
#   bash run_e2.sh <cifar10|cifar100> <seed> [<seed> ...]      # run inside tmux "pnt"
# Rerun copy (saves probabilities, ours_coh_ts). Log: /ephemeral/trinhpn_uq/logs/cifar10/colaflow_e2r_<ds>_s<first>.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DS=${1:?usage: run_e2.sh <ds> <seeds...>}; shift
FIRST=${1:?seed}
PY=/ephemeral/trinhpn_uq/envs/director/bin/python
export TMPDIR=/ephemeral/trinhpn_uq/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=/ephemeral/trinhpn_uq/logs/cifar10/colaflow_e2r_${DS}_s${FIRST}.log
for SEED in "$@"; do
  ok=0
  for attempt in $(seq 1 40); do
    echo "[$(date +%H:%M:%S)] e2 $DS s$SEED attempt $attempt" | tee -a "$LOG"
    "$PY" "$HERE/e2_director_laplace.py" "$DS" "$SEED" 2>&1 | grep --line-buffered -v -i -E "warn|optimal_risk_area" | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then ok=1; break; fi
    if tail -n 40 "$LOG" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
      echo "[$(date +%H:%M:%S)] GPU memory busy, retrying in 120 s" | tee -a "$LOG"; sleep 120
    else break; fi
  done
  if [ "$ok" -eq 1 ]; then echo "E2_${DS}_s${SEED}_DONE" | tee -a "$LOG"; else echo "E2_${DS}_s${SEED}_FAILED" | tee -a "$LOG"; fi
done
