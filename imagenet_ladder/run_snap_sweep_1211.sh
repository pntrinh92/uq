#!/usr/bin/env bash
# Is CoDeS (in_r1_noada) still straightening at the end of training? Euler-step sweep (12, 24, 48) of its 10k and 20k
# snapshots, same evaluation as run_overnight_1211.sh (written 12-11 19:05 UTC for the 12-12 report).
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
export UQ_CKPT_DIR=/data/trinhpn/uq_ckpt/imagenet LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=12 COMPILE_EXPERT_INTERP=1
export COMPILE_INIT= COMPILE_ADAPTER_RANK=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=$UQ_CKPT_DIR
LOGS=/data/trinhpn/uq_logs/imagenet
for st in 10000 20000; do
  tag=in_r1_noada_$((st / 1000))k
  for attempt in $(seq 1 30); do
    RAMP_SEC=60 bash ../budget_wait.sh 4500
    (cd ../colaflow_pilots && COMPILE_NO_ADA=1 RE_MIN_FREE_MB=5000 NUM_THREADS=8 \
      $PY resolution_eval.py "$CK/in_r1_noada_step${st}_flownet.pt" "$tag" 12,24,48 2>&1 | grep --line-buffered -v -i warn \
      | tee -a "$LOGS/sweep_$tag.log")
    grep -q "RESOLUTION_EVAL_DONE" "$LOGS/sweep_$tag.log" && { echo "SNAP_${tag}_DONE"; break; }
    tail -n 40 "$LOGS/sweep_$tag.log" | grep -qE "OutOfMemoryError|no GPU with|out of memory" || { echo "SNAP_${tag}_FAILED"; break; }
    sleep 120
  done
done
echo "[$(date -u +%H:%M)] SNAP_SWEEP_END"
