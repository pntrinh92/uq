#!/usr/bin/env bash
# Retry wrapper for expert_laplace.py on the shared GPUs 2/5 (2026-12-11): waits for the 65 GiB budget, retries on
# "no GPU with" / out-of-memory every 120 s; the run resumes from the sets already saved in its npz.
#   bash run_expert_laplace.sh <ckpt> <tag> <N> <log>     (env: EL_* options of expert_laplace.py)
cd "$(dirname "$0")"; source /ephemeral/trinhpn_uq/env.sh
export LADDER=${LADDER:-cifar10} EL_MIN_FREE_MB=${EL_MIN_FREE_MB:-5500} EL_BS=${EL_BS:-4}
for attempt in $(seq 1 200); do
  RAMP_SEC=120 bash ../budget_wait.sh ${EL_NEED_MB:-7000}
  $PY expert_laplace.py "$1" "$2" "$3" 2>&1 | grep --line-buffered -v -i warn | tee -a "$4"
  rc=${PIPESTATUS[0]}; [ $rc -eq 0 ] && { echo "EL_RUN_OK $2 n$3"; exit 0; }
  tail -n 30 "$4" | grep -qE "no GPU with|out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED" || { echo "EL_RUN_FAILED $2 n$3 rc=$rc"; exit 1; }
  echo "[$(date -u +%H:%M)] GPU memory busy, retry in 120 s"; sleep 120
done
