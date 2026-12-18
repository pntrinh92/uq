#!/bin/bash
# 2026-12-17: readout compile on ViT-B orig: ten matched arms in one process (with / without FM, with / without the thermostat's noise, with / without labels),
# then the laws of every arm and the evaluation with the thermostat off / on. q26.sh GPU TAG [train options]
export CUDA_VISIBLE_DEVICES=$1; TAG=$2; shift 2; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib.sh
step 9500 rc_${TAG}_train $PY readout_compile.py train $TAG --mem 0.105 "$@" || exit 1
step 6000 rc_${TAG}_fit $PY readout_compile.py fit $TAG --mem 0.06 || exit 1
step 8500 rc_${TAG}_eval $PY readout_compile.py eval $TAG --mem 0.1 --bs 20 --n 5000
echo "$(date -u +%H:%M) lane q26 $TAG done"
