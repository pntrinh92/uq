#!/bin/bash
# 2026-12-16: reruns of the two ViT-L jobs that ran out of memory in jobs/q6.sh at MEM 0.08 (6.33 GiB): same commands,
# MEM 0.10 and batch 25. GPU 1.
GPU=${GPU:-1}; L=vit_large_patch16_224.augreg_in21k_ft_in1k; MEM=0.10; BS=25
OODS="calB,test,ninco,ssb_hard,inaturalist,openimage_o,textures,imagenet_o,dtd"
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OOD_SETS="ninco,ssb_hard,inaturalist,openimage_o,textures,imagenet_o,dtd"
cd /home/ai4life/trinhpn/uq/readout_sde; R=/ephemeral/trinhpn_uq/rsde
waitfree() { while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $1"; sleep 120; done; }
step() { need=$1; log=$2; shift 2; waitfree $need; echo "$(date -u +%H:%M) start $log"; "$@" > logs/$log.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; return $rc; }
[ -f $R/res/ood_vitl.npz ] || step 8500 ood_vitl $PY rsde2.py run $L ood_vitl ou:0.5 --sets $OODS --n 10000 --S 32 --bs $BS --mem $MEM
[ -f $R/res/dac_vitl.npy ] || step 8500 dac_vitl $PY dac.py $L dac_vitl 0.5 --n 5000 --S 32 --bs $BS --mem $MEM
echo "$(date -u +%H:%M) lane done"
