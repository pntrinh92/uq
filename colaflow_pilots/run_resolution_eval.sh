#!/usr/bin/env bash
# bash run_resolution_eval.sh <ladder> <ckpt> <tag> [Ns] : forward-only multi-resolution eval under the 65 GiB budget
cd "$(dirname "$0")"; source /ephemeral/trinhpn_uq/env.sh
export LADDER=$1 RE_MIN_FREE_MB=${RE_MIN_FREE_MB:-5000}
for attempt in $(seq 1 100); do
  RAMP_SEC=90 bash ../budget_wait.sh ${RE_NEED_MB:-4500}
  $PY resolution_eval.py "$2" "$3" ${4:-12,24,48} 2>&1 | grep --line-buffered -v -i warn | tee -a logs_resolution_eval_${1}_$3.log
  rc=${PIPESTATUS[0]}; [ $rc -eq 0 ] && { echo "RE_RUN_OK $3"; exit 0; }
  tail -n 30 logs_resolution_eval_${1}_$3.log | grep -qE "no GPU with|out of memory|OutOfMemoryError" || { echo "RE_RUN_FAILED $3 rc=$rc"; exit 1; }
  echo "[$(date -u +%H:%M)] GPU memory busy, retry in 120 s"; sleep 120
done
