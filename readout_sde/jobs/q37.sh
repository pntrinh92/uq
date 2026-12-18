#!/bin/bash
# 2026-12-17: the matched test (no FM / fixed-clock FM, both with drop-path) on another backbone, 100k local training images with random mirror, no labels.
# q37.sh GPU TAG MODEL ARMS STEPS SEED AFTER_PID   then laws, evaluation with the thermostat off / on, and the sub-step test
export CUDA_VISIBLE_DEVICES=$1; TAG=$2; M=$3; ARMS=$4; STEPS=$5; SEED=$6; AFTER=${7:-}; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib3.sh; S=/ephemeral/trinhpn_uq/rsde
[ -n "$AFTER" ] && while [ -d /proc/$AFTER ]; do sleep 30; done
step ${NEED:-7700} arms_${TAG}_train $PY train_arms.py train $TAG --model $M --arms $ARMS --steps $STEPS --seed $SEED --micro 16 --mem ${MEM:-0.078} || exit 1
L=""; SUB="$M=network"; for a in ${ARMS//,/ }; do L="$L arm:$TAG:$a"; SUB="$SUB arm:$TAG:$a=$a"; done
CF_MEM=0.045 FIT_BS=50 step 5200 arms_${TAG}_fit $PY compile_eval.py fit $L || exit 1
run() { [ -f $S/res/$2.npz ] || step 5600 $2 $PY compile_eval.py run $1 $2 flip ou:0.3 ou:0.4 ou:0.5 ou:0.6 ou:0.7 opt:1.58 opt:2.45 opt:3.70 ou:0.5+flip opt:2.45+flip --S 32 --bs 50 --n 5000 --mem 0.05; }
run $M ar_${TAG}_network; for a in ${ARMS//,/ }; do run arm:$TAG:$a ar_${TAG}_$a; done
step 3200 substep_$TAG $PY substep.py $SUB --n 2500 --mem 0.02
echo "$(date -u +%H:%M) lane q37 $TAG done"
