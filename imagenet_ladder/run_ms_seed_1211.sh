#!/usr/bin/env bash
# bash run_ms_seed_1211.sh <tag> <init tag> <seed> [steps (5000)]   (written 12-11 23:12 UTC for the 12-12 report)
# Seeds of the CoDeS multi-step fine-tune (r1_ms, run_ms_finetune_1211.sh): same recipe (rollouts cycled over 12/24/48
# Euler steps, FM kept, no labels, lr 3e-5, rollout weight on from step 0), started from another CoDeS seed
# (<init tag>_flownet.pt), with its own data-order seed. Then the Euler sweep 12..48 only (no shift benchmarks).
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
TAG=${1:?usage: run_ms_seed_1211.sh <tag> <init tag> <seed> [steps]}; INIT_TAG=${2:?}; SEED=${3:?}; STEPS=${4:-5000}
LOGS=/data/trinhpn/uq_logs/imagenet
export UQ_CKPT_DIR=/data/trinhpn/uq_ckpt/imagenet
CK=$UQ_CKPT_DIR
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=12
export COMPILE_EXPERT_INTERP=1 COMPILE_ADAPTER_RANK=0 COMPILE_NO_ADA=1
echo "[$(date -u +%H:%M)] $TAG: init $INIT_TAG, seed $SEED, ROLL_MULTI 12,24,48, lr 3e-5, $STEPS steps"
for attempt in $(seq 1 100); do
  RAMP_SEC=60 bash ../budget_wait.sh 9000
  echo "[$(date -u +%H:%M:%S)] train attempt $attempt" | tee -a "$LOGS/train_$TAG.log"
  COMPILE_TAG=$TAG COMPILE_INIT=$CK/${INIT_TAG}_flownet.pt COMPILE_SEED=$SEED COMPILE_LR=3e-5 COMPILE_ROLL_MULTI=12,24,48 \
  COMPILE_ROLLOUT_START=-1000 COMPILE_DATA=train,train2,train3a,train3b,train3c COMPILE_LAM_KL=0.1 COMPILE_LAM_CE=0 \
  COMPILE_ROLL_BATCH=64 COMPILE_ROLL_CKPT=1 COMPILE_SNAPSHOTS= COMPILE_MIN_FREE_MB=9000 NUM_THREADS=8 \
    $PY compile_flow.py train "$STEPS" 2>&1 | grep --line-buffered -v -i warn | tee -a "$LOGS/train_$TAG.log"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] && break
  tail -n 40 "$LOGS/train_$TAG.log" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory" \
    || { echo "MSSEED_TRAIN_FAILED rc=$rc"; exit 1; }
  echo "[$(date -u +%H:%M:%S)] GPU memory busy, retry in 120 s"; sleep 120
done
[ -f "$CK/${TAG}_flownet.pt" ] || { echo "MSSEED_TRAIN_FAILED (no checkpoint)"; exit 1; }
echo "[$(date -u +%H:%M)] MSSEED_TRAIN_DONE"
export COMPILE_INIT=
for attempt in $(seq 1 30); do
  RAMP_SEC=60 bash ../budget_wait.sh 4500
  (cd ../colaflow_pilots && RE_MIN_FREE_MB=5000 NUM_THREADS=8 \
    $PY resolution_eval.py "$CK/${TAG}_flownet.pt" "$TAG" 12,24,36,48 2>&1 | grep --line-buffered -v -i warn \
    | tee -a "$LOGS/sweep_$TAG.log")
  grep -q "RESOLUTION_EVAL_DONE" "$LOGS/sweep_$TAG.log" && { echo "[$(date -u +%H:%M)] MSSEED_SWEEP_DONE"; break; }
  tail -n 40 "$LOGS/sweep_$TAG.log" | grep -qE "OutOfMemoryError|no GPU with|out of memory" || { echo "MSSEED_SWEEP_FAILED"; break; }
  sleep 120
done
echo "[$(date -u +%H:%M)] MSSEED_END"
