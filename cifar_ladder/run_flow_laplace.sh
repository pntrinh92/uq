#!/usr/bin/env bash
# Flow as the main model, uncertainty from the flow itself (2026-11-27): flow_laplace.py on one compiled flow, on a
# shared GPU with retry after out-of-memory (the KFAC factors are cached, so a retry skips the fit).
#   bash run_flow_laplace.sh <ladder> <tag>        # e.g. cifar10 ode_dset_ourloss; run inside tmux "pnt"
# Log: /ephemeral/trinhpn_uq/logs/<ladder>/flow_laplace_<tag><FL_SUFFIX>.log (FL_* variables are passed through). Prints FLOW_LAPLACE_<tag>_DONE / _FAILED.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export LADDER=${1:?usage: run_flow_laplace.sh <ladder> <tag>} GPU_ALLOW_SHARED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TAG=${2:?usage: run_flow_laplace.sh <ladder> <tag>}
LOG=/ephemeral/trinhpn_uq/logs/$LADDER/flow_laplace_$TAG${FL_SUFFIX:-}.log
cd "$HERE"
for attempt in $(seq 1 100); do
  echo "[$(date +%H:%M:%S)] flow_laplace $TAG attempt $attempt" | tee -a "$LOG"
  NUM_THREADS=8 $PY flow_laplace.py "$TAG" 2>&1 | grep --line-buffered -v -i warn | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then echo "FLOW_LAPLACE_${TAG}${FL_SUFFIX:-}_DONE"; exit 0; fi
  if tail -n 40 "$LOG" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
    echo "[$(date +%H:%M:%S)] GPU memory busy, retrying in 120 s" | tee -a "$LOG"; sleep 120
  else
    echo "FLOW_LAPLACE_${TAG}${FL_SUFFIX:-}_FAILED (rc=$rc)"; exit 1
  fi
done
echo "FLOW_LAPLACE_${TAG}${FL_SUFFIX:-}_FAILED (out of attempts)"; exit 1
