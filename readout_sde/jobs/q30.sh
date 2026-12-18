#!/bin/bash
# 2026-12-17: thermalized answer token of Qwen3-VL (vlm_readout.py). q30.sh GPU MODEL TAG BS MEM NEED
export CUDA_VISIBLE_DEVICES=$1; M=$2; T=$3; BS=$4; MEM=$5; NEED=$6; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib3.sh
[ -f /ephemeral/trinhpn_uq/rsde/vlm/y_trainB.npy ] || step 3200 vlm_options $PY vlm_readout.py options --n_fit 20000 --mem 0.025 || exit 1
[ -f /ephemeral/trinhpn_uq/rsde/vlm/laws_${M##*/}.pt ] || step $NEED vlm_${T}_fit $PY vlm_readout.py fit $M --n_fit 20000 --bs $BS --mem $MEM || exit 1
step $NEED vlm_${T}_run $PY vlm_readout.py run $M vlm_$T ou:0.2 ou:0.3 ou:0.4 ou:0.5 ou:0.6 ou:0.7 opt:1.58 opt:2.45 opt:3.70 perm:2 perm:4 --n 2500 --S 32 --bs $BS --mem $MEM
echo "$(date -u +%H:%M) lane q30 $T done"
