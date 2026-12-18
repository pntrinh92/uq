#!/usr/bin/env bash
# bash run_laplace_mc.sh <ladder> <flownet ckpt> <tag> : random-ODE Laplace predictive (laplace_mc.py) under the 65 GiB
# budget, retried after out-of-memory kills (the script resumes from its npz / KFAC files)
cd "$(dirname "$0")"; source /ephemeral/trinhpn_uq/env.sh
export LADDER=$1
for attempt in $(seq 1 100); do
  RAMP_SEC=120 bash ../budget_wait.sh ${LM_NEED_MB:-9000}
  $PY laplace_mc.py "$2" "$3" 2>&1 | grep --line-buffered -v -i warn | tee -a logs_laplace_mc_${1}_$3.log
  rc=${PIPESTATUS[0]}; [ $rc -eq 0 ] && { echo "LM_RUN_OK $3"; exit 0; }
  tail -n 30 logs_laplace_mc_${1}_$3.log | grep -qE "no GPU with|out of memory|OutOfMemoryError" || { echo "LM_RUN_FAILED $3 rc=$rc"; exit 1; }
  echo "[$(date -u +%H:%M)] GPU memory busy, retry in 120 s"; sleep 120
done
