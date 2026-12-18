#!/usr/bin/env bash
# CoLa-Flow pilots (2026-12-04) on a shared GPU with retry after out-of-memory.
#   bash run_pilot.sh p2 <n_steps>     # coherent vs incoherent linearized Laplace, N Euler steps
#   bash run_pilot.sh p1               # noise energy reaching the logits
# Log: /ephemeral/trinhpn_uq/logs/cifar10/colaflow_<name>.log. Prints PILOT_<name>_DONE / _FAILED.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export LADDER=cifar10 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
KIND=${1:?usage: run_pilot.sh p1 | p2 <n_steps>}
case "$KIND" in
  p1) NAME=p1; CMD=("$PY" p1_noise_energy.py) ;;
  p2) NAME=p2_N${2:?n_steps}; CMD=("$PY" p2_step_sweep.py "$2") ;;
  *) echo "unknown pilot $KIND"; exit 1 ;;
esac
LOG=/ephemeral/trinhpn_uq/logs/cifar10/colaflow_$NAME.log
cd "$HERE"
for attempt in $(seq 1 60); do
  echo "[$(date +%H:%M:%S)] $NAME attempt $attempt" | tee -a "$LOG"
  NUM_THREADS=8 "${CMD[@]}" 2>&1 | grep --line-buffered -v -i warn | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then echo "PILOT_${NAME}_DONE"; exit 0; fi
  if tail -n 40 "$LOG" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
    echo "[$(date +%H:%M:%S)] GPU memory busy, retrying in 120 s" | tee -a "$LOG"; sleep 120
  else
    echo "PILOT_${NAME}_FAILED (rc=$rc)"; exit 1
  fi
done
echo "PILOT_${NAME}_FAILED (out of attempts)"; exit 1
