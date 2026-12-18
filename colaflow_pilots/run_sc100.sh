#!/usr/bin/env bash
# Sidecar on CIFAR-100 (2026-12-04): tune phase (KFAC fit + calB), then test / shift / OOD in parallel on separate GPUs.
#   bash run_sc100.sh        # inside tmux "pnt"; logs /ephemeral/trinhpn_uq/logs/cifar10/colaflow_sc100_<phase>.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export LADDER=cifar100 TMPDIR=/ephemeral/trinhpn_uq/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SC100_MIN_FREE_MB=9000
LOGD=/ephemeral/trinhpn_uq/logs/cifar10
run() {
  local name=$1; shift
  local log=$LOGD/colaflow_sc100_$name.log
  for attempt in $(seq 1 60); do
    echo "[$(date +%H:%M:%S)] sc100 $name attempt $attempt" | tee -a "$log"
    "$PY" "$HERE/sidecar_c100.py" "$@" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$log"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then echo "SC100_${name}_OK" | tee -a "$log"; return 0; fi
    if tail -n 40 "$log" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
      echo "[$(date +%H:%M:%S)] GPU memory busy, retrying in 120 s" | tee -a "$log"; sleep 120
    else echo "SC100_${name}_FAILED" | tee -a "$log"; return 1; fi
  done
  return 1
}
run tune tune || exit 1
run test test &
sleep 90
run shift shift &
sleep 90
run ood svhn cifar10 lsun dtd noise &
wait
echo "SC100_ALL_DONE" | tee -a "$LOGD/colaflow_sc100_tune.log"
