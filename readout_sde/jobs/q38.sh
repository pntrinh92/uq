#!/bin/bash
# 2026-12-17: thermalized answer token, Qwen3-VL, larger memory cap (the 5.5 GiB cap of q33 was too small). q38.sh GPU MODEL TAG BS MEM NEED N
export CUDA_VISIBLE_DEVICES=$1; M=$2; T=$3; BS=$4; MEM=$5; NEED=$6; N=$7; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib3.sh
step $NEED vlm_${T}_run $PY vlm_readout.py run $M vlm_$T ou:0.2 ou:0.3 ou:0.4 ou:0.5 ou:0.6 ou:0.7 ou:0.8 opt:1.58 opt:2.45 opt:3.70 opt:5 --n $N --S 32 --bs $BS --mem $MEM
echo "$(date -u +%H:%M) lane q38 $T done"
