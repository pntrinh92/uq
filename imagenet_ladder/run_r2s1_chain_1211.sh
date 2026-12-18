#!/usr/bin/env bash
# Second seed of the no-FM self-distillation control (in_r2_sd = R2) for the 12-12 weekly report (written 12-11 18:55 UTC).
# Training is pinned to GPU 5 (GPU_PREFER=5) so it does not slow the CoDeS seed r1_s2 on GPU 2. Then the same evals
# as run_overnight_1211.sh gives the CoDeS seeds: Euler-step sweep 6..48 and the shift benchmarks.
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
LOGS=/data/trinhpn/uq_logs/imagenet
CK=/data/trinhpn/uq_ckpt/imagenet
TAG=r2_s1
GPU_PREFER=5 COMPILE_NO_ADA=1 COMPILE_DROPPATH=0.1 COMPILE_NO_FM=1 COMPILE_SEED=1 \
  bash run_controls_imagenet.sh "$TAG" 2>&1 | tee -a "$LOGS/chain_$TAG.log"
grep -q "CONTROL_${TAG}_DONE" "$LOGS/chain_$TAG.log" || { echo "R2S1_CHAIN_FAILED"; exit 1; }

export UQ_CKPT_DIR=$CK LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=12 COMPILE_EXPERT_INTERP=1
export COMPILE_INIT= COMPILE_ADAPTER_RANK=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for attempt in $(seq 1 30); do
  RAMP_SEC=60 bash ../budget_wait.sh 4500
  (cd ../colaflow_pilots && COMPILE_NO_ADA=1 RE_MIN_FREE_MB=5000 NUM_THREADS=8 \
    $PY resolution_eval.py "$CK/${TAG}_flownet.pt" "$TAG" 6,12,18,24,36,48 2>&1 | grep --line-buffered -v -i warn \
    | tee -a "$LOGS/sweep_$TAG.log")
  grep -q "RESOLUTION_EVAL_DONE" "$LOGS/sweep_$TAG.log" && { echo "SWEEP_${TAG}_DONE"; break; }
  tail -n 40 "$LOGS/sweep_$TAG.log" | grep -qE "OutOfMemoryError|no GPU with|out of memory" || { echo "SWEEP_${TAG}_FAILED"; break; }
  sleep 120
done
(cd ../colaflow_pilots && COMPILE_NO_ADA=1 bash run_bench.sh calB,v2,sketch,r,a,c "$TAG=$CK/${TAG}_flownet.pt") \
  && echo "BENCH_${TAG}_DONE"
echo "[$(date -u +%H:%M)] R2S1_CHAIN_END"
