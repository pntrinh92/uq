#!/bin/bash
# 2026-12-17: laws of the answer token. q35.sh GPU MODEL TAG BS MEM NEED NFIT   (q33.sh waits for the laws and then runs the evaluation)
export CUDA_VISIBLE_DEVICES=$1; M=$2; T=$3; BS=$4; MEM=$5; NEED=$6; N=$7; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib2.sh
step $NEED vlm_${T}_fit $PY vlm_readout.py fit $M --n_fit $N --bs $BS --mem $MEM; echo "$(date -u +%H:%M) lane q35 $T done"
