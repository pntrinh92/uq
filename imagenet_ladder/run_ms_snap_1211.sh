#!/usr/bin/env bash
# Euler-step sweep (12, 24, 48) of the 2.5k-step snapshot of the CoDeS multi-step fine-tune (r1_ms), tag r1_ms_2500
# (written 12-11 22:30 UTC for the 12-12 report): how fast does the multi-step rollout close the gap?
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
export UQ_CKPT_DIR=/data/trinhpn/uq_ckpt/imagenet LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=12 COMPILE_EXPERT_INTERP=1
export COMPILE_INIT= COMPILE_ADAPTER_RANK=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=$UQ_CKPT_DIR
LOGS=/data/trinhpn/uq_logs/imagenet
tag=r1_ms_2500
for attempt in $(seq 1 30); do
  RAMP_SEC=60 bash ../budget_wait.sh 4500
  (cd ../colaflow_pilots && COMPILE_NO_ADA=1 RE_MIN_FREE_MB=5000 NUM_THREADS=8 \
    $PY resolution_eval.py "$CK/r1_ms_step2500_flownet.pt" "$tag" 12,24,48 2>&1 | grep --line-buffered -v -i warn \
    | tee -a "$LOGS/sweep_$tag.log")
  grep -q "RESOLUTION_EVAL_DONE" "$LOGS/sweep_$tag.log" && { echo "MS_SNAP_DONE"; break; }
  tail -n 40 "$LOGS/sweep_$tag.log" | grep -qE "OutOfMemoryError|no GPU with|out of memory" || { echo "MS_SNAP_FAILED"; break; }
  sleep 120
done
echo "[$(date -u +%H:%M)] MS_SNAP_END"
