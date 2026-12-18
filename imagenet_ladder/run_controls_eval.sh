#!/usr/bin/env bash
# Evaluation part of run_controls_imagenet.sh only (12-11): R1 / R2 trained, but their bash read run_controls_imagenet.sh
# after it was edited at 09:43 and died before evaluating ("line 41: name: unbound variable"). Usage (export the same
# switches as for training, e.g. COMPILE_NO_ADA=1):  bash run_controls_eval.sh <tag>
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
TAG=${1:?usage: run_controls_eval.sh <tag>}
export UQ_CKPT_DIR=/data/trinhpn/uq_ckpt/imagenet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=12
export COMPILE_EXPERT_INTERP=1 COMPILE_TAG=$TAG COMPILE_INIT= COMPILE_ADAPTER_RANK=0
LOGS=/data/trinhpn/uq_logs/imagenet
for attempt in $(seq 1 100); do
  bash ../budget_wait.sh 4500
  cd ../colaflow_pilots
  RE_MIN_FREE_MB=5000 NUM_THREADS=8 $PY resolution_eval.py "$UQ_CKPT_DIR/${TAG}_flownet.pt" "$TAG" 12,24 2>&1 \
    | grep --line-buffered -v -i warn | tee -a "$LOGS/reseval_$TAG.log"
  rc=${PIPESTATUS[0]}
  cd ../imagenet_ladder
  [ "$rc" -eq 0 ] && break
  tail -n 40 "$LOGS/reseval_$TAG.log" | grep -qE "OutOfMemoryError|no GPU with|out of memory" || { echo "EVAL_${TAG}_FAILED"; exit 1; }
  sleep 120
done
cd ../colaflow_pilots
$PY resolution_eval.py --analyze "$TAG" 2>&1 | grep -v -i warn | tee -a "$LOGS/reseval_$TAG.log"
$PY ts_compare.py in_e12i "$TAG" 2>&1 | grep -v -i warn | tee -a "$LOGS/reseval_$TAG.log"
echo "EVAL_${TAG}_DONE" | tee -a "$LOGS/reseval_$TAG.log"
