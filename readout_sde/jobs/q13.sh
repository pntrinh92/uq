#!/bin/bash
# 2026-12-16: DSM residual network on top of the class mixture (rsde_score.py train --base mix), GPU 6, 2.4 GiB cap.
GPU=${GPU:-6}; M=vit_base_patch16_224.orig_in21k_ft_in1k
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd /home/ai4life/trinhpn/uq/readout_sde
while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge 3000 ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB"; sleep 120; done
echo "$(date -u +%H:%M) start score_train_mix"; $PY rsde_score.py train $M --base mix --mem 0.03 --steps 8000 --ema 0.999 > logs/score_train_mix.log 2>&1; rc=$?
echo "$(date -u +%H:%M) end score_train_mix rc=$rc"
