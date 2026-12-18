#!/bin/bash
# 2026-12-17: matched arms of the full compile (train_arms.py): q28.sh GPU TAG ARMS STEPS SEED [options], then laws and evaluation of every arm
export CUDA_VISIBLE_DEVICES=$1; TAG=$2; ARMS=$3; STEPS=$4; SEED=$5; shift 5; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib2.sh
step ${NEED:-9800} arms_${TAG}_train $PY train_arms.py train $TAG --arms $ARMS --steps $STEPS --seed $SEED --mem ${MEM:-0.1} "$@" || exit 1
L=""; for a in ${ARMS//,/ }; do L="$L arm:$TAG:$a"; done
CF_MEM=0.06 FIT_BS=100 step 6400 arms_${TAG}_fit $PY compile_eval.py fit $L || exit 1
for a in ${ARMS//,/ }; do step 5900 ar_${TAG}_$a $PY compile_eval.py run arm:$TAG:$a ar_${TAG}_$a flip ou:0.3 ou:0.4 ou:0.5 ou:0.6 ou:0.7 opt:1.58 opt:2.45 opt:3.70 ou:0.5+flip opt:2.45+flip --S 32 --bs 50 --n 5000 --mem 0.05; done
echo "$(date -u +%H:%M) lane q28 $TAG done"
