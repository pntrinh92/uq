#!/usr/bin/env bash
# bash run_bench.sh <sets> name=<teacher | timm:<name> | *_flownet.pt | folded .pt> ...   (2026-12-11)
# Folds each straightened field (*_flownet.pt) into a plain timm ViT-B (fold_check.py, which also checks that the
# folded ViT reproduces the field) and runs bench_eval.py on the given sets, under the 65 GiB budget.
cd "$(dirname "$0")"; source /ephemeral/trinhpn_uq/env.sh
export LADDER=imagenet
FOLD=/data/trinhpn/uq_ckpt/imagenet/folded; mkdir -p "$FOLD"
SETS=$1; shift
specs=()
for a in "$@"; do
  name=${a%%=*}; spec=${a#*=}
  if [[ $spec == *_flownet.pt ]]; then
    if [ ! -f "$FOLD/$name.pt" ]; then
      RAMP_SEC=30 bash ../budget_wait.sh 5000
      $PY fold_check.py "$spec" 512 "$FOLD/$name.pt" 2>&1 | grep --line-buffered -v -i warn | tee -a "$FOLD/fold_$name.log"
      [ -f "$FOLD/$name.pt" ] || { echo "FOLD_FAILED $name"; exit 1; }
    fi
    spec=$FOLD/$name.pt
  fi
  specs+=("$name=$spec")
done
LOG=/data/trinhpn/uq_logs/imagenet/bench_eval.log
for attempt in $(seq 1 100); do
  RAMP_SEC=120 bash ../budget_wait.sh ${BENCH_NEED_MB:-9000}
  $PY bench_eval.py run "$SETS" "${specs[@]}" 2>&1 | grep --line-buffered -v -i warn | tee -a $LOG
  rc=${PIPESTATUS[0]}; [ $rc -eq 0 ] && { echo "BENCH_OK $SETS ${specs[*]}"; exit 0; }
  tail -n 30 $LOG | grep -qE "no GPU with|out of memory|OutOfMemoryError" || { echo "BENCH_FAILED rc=$rc"; exit 1; }
  echo "[$(date -u +%H:%M)] GPU memory busy, retry in 120 s"; sleep 120
done
