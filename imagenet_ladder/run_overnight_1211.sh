#!/usr/bin/env bash
# Overnight evaluations for the 12-12 weekly report (written 12-11 ~18:40 UTC; do not edit while running).
#   1. Euler-step sweep 6..48 for the zero-parameter straightened field (in_r1_noada, the report's "CoDeS"), the untrained
#      continuous completion (in_init) and the two controls (in_r2_sd no-FM self-distillation, in_ce label fine-tune).
#      resolution_eval only computes the step counts missing from each tag's npz (12 and 24 exist).
#   2. Standard shift benchmarks (calB for T, V2, Sketch, R, A, C) for the label fine-tune control.
#   3. When the two new seeds of in_r1_noada (r1_s1, r1_s2; run_controls_imagenet.sh in tmux r1s1/r1s2) finish:
#      the same step sweep and the shift benchmarks for each.
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
export UQ_CKPT_DIR=/data/trinhpn/uq_ckpt/imagenet LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=12 COMPILE_EXPERT_INTERP=1
export COMPILE_INIT= COMPILE_ADAPTER_RANK=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=$UQ_CKPT_DIR
LOGS=/data/trinhpn/uq_logs/imagenet
STEPS=6,12,18,24,36,48

sweep() {   # sweep <tag> <ckpt> <no_ada 0|1>
  local tag=$1 ckpt=$2 noada=$3
  for attempt in $(seq 1 60); do
    RAMP_SEC=60 bash ../budget_wait.sh 4500
    (cd ../colaflow_pilots && COMPILE_NO_ADA=$noada RE_MIN_FREE_MB=5000 NUM_THREADS=8 \
      $PY resolution_eval.py "$ckpt" "$tag" $STEPS 2>&1 | grep --line-buffered -v -i warn | tee -a "$LOGS/sweep_$tag.log")
    rc=${PIPESTATUS[0]}
    if grep -q "RESOLUTION_EVAL_DONE" <(tail -n 3 "$LOGS/sweep_$tag.log"); then echo "SWEEP_${tag}_DONE"; return 0; fi
    tail -n 40 "$LOGS/sweep_$tag.log" | grep -qE "OutOfMemoryError|no GPU with|out of memory" || { echo "SWEEP_${tag}_FAILED rc=$rc"; return 1; }
    sleep 120
  done
}

bench() {   # bench <no_ada 0|1> name=ckpt ...
  local noada=$1; shift
  (cd ../colaflow_pilots && COMPILE_NO_ADA=$noada bash run_bench.sh calB,v2,sketch,r,a,c "$@")
}

echo "[$(date -u +%H:%M)] overnight evals start"
sweep in_r1_noada "$CK/in_r1_noada_flownet.pt" 1
sweep in_init "$CK/e12i_init_flownet.pt" 0
sweep in_r2_sd "$CK/in_r2_sd_flownet.pt" 1
sweep in_ce "$CK/in_ce_flownet.pt" 0
bench 0 ce="$CK/in_ce_flownet.pt" && echo "BENCH_ce_DONE"

for tag in r1_s1 r1_s2; do
  until grep -qE "CONTROL_${tag}_(DONE|FAILED)" "$LOGS/chain_${tag}.log" 2>/dev/null; do sleep 60; done
  if grep -q "CONTROL_${tag}_DONE" "$LOGS/chain_${tag}.log"; then
    sweep "$tag" "$CK/${tag}_flownet.pt" 1
    bench 1 "$tag=$CK/${tag}_flownet.pt" && echo "BENCH_${tag}_DONE"
  else
    echo "SKIP_${tag} (training failed)"
  fi
done
echo "[$(date -u +%H:%M)] OVERNIGHT_EVALS_DONE"
