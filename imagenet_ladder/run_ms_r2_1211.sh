#!/usr/bin/env bash
# bash run_ms_r2_1211.sh [steps (5000)]   (written 12-11 22:30 UTC for the 12-12 report)
# CONTROL for r1_ms: the same multi-step fine-tune applied to the no-FM self-distillation model (in_r2_sd), with its
# own recipe kept (no FM term, drop-path 0.1). Is FM needed for solver robustness once the rollout is multi-step?
# Below: the r1_ms description it was copied from.
# Multi-step consistency fine-tune of CoDeS (in_r1_noada): same recipe as run_controls_imagenet.sh (FM on the secants,
# rollout state + 0.1 KL to the ViT, no labels), but the rollout is cycled over 12 / 24 / 48 Euler steps
# (COMPILE_ROLL_MULTI; states matched at the block times, logits at t = 1), init = CoDeS, lr 3e-5, rollout weight on
# from step 0. Then the Euler sweep 12..48 and the shift benchmarks of the 12-step map. Tag r1_ms.
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
TAG=r2_ms
STEPS=${1:-5000}
LOGS=/data/trinhpn/uq_logs/imagenet
export UQ_CKPT_DIR=/data/trinhpn/uq_ckpt/imagenet
CK=$UQ_CKPT_DIR
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=12
export COMPILE_EXPERT_INTERP=1 COMPILE_ADAPTER_RANK=0 COMPILE_NO_ADA=1
echo "[$(date -u +%H:%M)] $TAG: init in_r2_sd (no FM, drop-path 0.1), ROLL_MULTI 12,24,48, lr 3e-5, $STEPS steps"
for attempt in $(seq 1 100); do
  bash ../budget_wait.sh 9000
  echo "[$(date -u +%H:%M:%S)] train attempt $attempt" | tee -a "$LOGS/train_$TAG.log"
  COMPILE_TAG=$TAG COMPILE_INIT=$CK/in_r2_sd_flownet.pt COMPILE_NO_FM=1 COMPILE_DROPPATH=0.1 COMPILE_LR=3e-5 COMPILE_ROLL_MULTI=12,24,48 \
  COMPILE_ROLLOUT_START=-1000 COMPILE_DATA=train,train2,train3a,train3b,train3c COMPILE_LAM_KL=0.1 COMPILE_LAM_CE=0 \
  COMPILE_ROLL_BATCH=64 COMPILE_ROLL_CKPT=1 COMPILE_SNAPSHOTS=2500 COMPILE_MIN_FREE_MB=9000 NUM_THREADS=8 \
    $PY compile_flow.py train "$STEPS" 2>&1 | grep --line-buffered -v -i warn | tee -a "$LOGS/train_$TAG.log"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] && break
  tail -n 40 "$LOGS/train_$TAG.log" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory" \
    || { echo "R2MS_TRAIN_FAILED rc=$rc"; exit 1; }
  echo "[$(date -u +%H:%M:%S)] GPU memory busy, retry in 120 s"; sleep 120
done
[ -f "$CK/${TAG}_flownet.pt" ] || { echo "R2MS_TRAIN_FAILED (no checkpoint)"; exit 1; }
echo "[$(date -u +%H:%M)] R2MS_TRAIN_DONE"
export COMPILE_INIT=
for attempt in $(seq 1 30); do
  RAMP_SEC=60 bash ../budget_wait.sh 4500
  (cd ../colaflow_pilots && RE_MIN_FREE_MB=5000 NUM_THREADS=8 \
    $PY resolution_eval.py "$CK/${TAG}_flownet.pt" "$TAG" 12,24,36,48 2>&1 | grep --line-buffered -v -i warn \
    | tee -a "$LOGS/sweep_$TAG.log")
  grep -q "RESOLUTION_EVAL_DONE" "$LOGS/sweep_$TAG.log" && { echo "[$(date -u +%H:%M)] R2MS_SWEEP_DONE"; break; }
  tail -n 40 "$LOGS/sweep_$TAG.log" | grep -qE "OutOfMemoryError|no GPU with|out of memory" || { echo "R2MS_SWEEP_FAILED"; break; }
  sleep 120
done
# (no shift benchmarks for this control)
echo "[$(date -u +%H:%M)] R2MS_END"
