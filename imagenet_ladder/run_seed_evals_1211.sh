#!/usr/bin/env bash
# bash run_seed_evals_1211.sh <tag>   (written 12-11 19:30 UTC for the 12-12 report)
# Starts the CoDeS-seed evals of run_overnight_1211.sh (Euler sweep 6..48, shift benchmarks) as soon as the seed's
# training chain prints CONTROL_<tag>_DONE, instead of queueing behind the other seed. run_overnight_1211.sh repeats them
# later as near no-ops (resolution_eval computes only missing step counts; bench_eval skips pairs already on disk).
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
TAG=${1:?usage: run_seed_evals_1211.sh <tag>}
export UQ_CKPT_DIR=/data/trinhpn/uq_ckpt/imagenet LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=12 COMPILE_EXPERT_INTERP=1
export COMPILE_INIT= COMPILE_ADAPTER_RANK=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=$UQ_CKPT_DIR
LOGS=/data/trinhpn/uq_logs/imagenet
until grep -qE "CONTROL_${TAG}_(DONE|FAILED)" "$LOGS/chain_${TAG}.log" 2>/dev/null; do sleep 60; done
grep -q "CONTROL_${TAG}_DONE" "$LOGS/chain_${TAG}.log" || { echo "SEEDEVAL_${TAG}_SKIP (training failed)"; exit 1; }
for attempt in $(seq 1 30); do
  RAMP_SEC=60 bash ../budget_wait.sh 4500
  (cd ../colaflow_pilots && COMPILE_NO_ADA=1 RE_MIN_FREE_MB=5000 NUM_THREADS=8 \
    $PY resolution_eval.py "$CK/${TAG}_flownet.pt" "$TAG" 6,12,18,24,36,48 2>&1 | grep --line-buffered -v -i warn \
    | tee -a "$LOGS/sweep_$TAG.log")
  grep -q "RESOLUTION_EVAL_DONE" "$LOGS/sweep_$TAG.log" && { echo "SEEDEVAL_SWEEP_${TAG}_DONE"; break; }
  tail -n 40 "$LOGS/sweep_$TAG.log" | grep -qE "OutOfMemoryError|no GPU with|out of memory" || { echo "SEEDEVAL_SWEEP_${TAG}_FAILED"; break; }
  sleep 120
done
(cd ../colaflow_pilots && COMPILE_NO_ADA=1 bash run_bench.sh calB,v2,sketch,r,a,c "$TAG=$CK/${TAG}_flownet.pt") \
  && echo "SEEDEVAL_BENCH_${TAG}_DONE"
echo "[$(date -u +%H:%M)] SEEDEVAL_${TAG}_END"
