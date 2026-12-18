#!/bin/bash
# 2026-12-16: score-matched thermostat (rsde_score.py) on ViT-B orig: extract whitened training tokens -> DSM denoiser ->
# law-invariance diagnostic -> readout evaluation against OU on the same sets. GPU 1, small memory caps, waits for free memory.
GPU=${GPU:-1}; M=vit_base_patch16_224.orig_in21k_ft_in1k
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd /home/ai4life/trinhpn/uq/readout_sde; R=/ephemeral/trinhpn_uq/rsde
waitfree() { while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $1"; sleep 120; done; }
step() { need=$1; log=$2; shift 2; waitfree $need; echo "$(date -u +%H:%M) start $log"; "$@" > logs/$log.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; return $rc; }
[ -f $R/score/$M.tok.npy ] || step 3000 score_extract_orig $PY rsde_score.py extract $M --mem 0.03 --bs 64 --workers 24 || exit 1
[ -f $R/score/$M.den.pt ] || step 2500 score_train_orig $PY rsde_score.py train $M --mem 0.03 || exit 1
step 2000 score_inv_orig $PY rsde_score.py inv $M --mem 0.02 --s 0.7 --iters 16
[ -f $R/res/sm_orig.npz ] || step 6500 sm_orig $PY rsde_score.py run $M sm_orig ou:0.5 ou:0.6 ou:0.7 ou:0.8 sm:0.6+smz:1 sm:0.7+smz:1 \
    sm:0.5 sm:0.6 sm:0.7 sm:0.8 sm:0.9 sm:0.6+smn:4 sm:0.7+smn:4 sm:0.8+smn:4 sm:0.7+smr:4 \
    --sets calB,test,v2,sketch,r,a,c --n 5000 --S 32 --bs 50 --mem 0.07
echo "$(date -u +%H:%M) lane done"
