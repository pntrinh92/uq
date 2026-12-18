#!/bin/bash
# 2026-12-16: score models for the thermostat on ViT-B orig (rsde_score.py): law-invariance diagnostics of lin / net / mix,
# DSM residual network on top of the class mixture, readout evaluation (OU, gm, net, mix, mix n=4, mixnet, smoothed target),
# and the eigenvalue-floor ablation of OU. GPU 1, small caps, waits for free memory.
GPU=${GPU:-1}; M=vit_base_patch16_224.orig_in21k_ft_in1k
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd /home/ai4life/trinhpn/uq/readout_sde; R=/ephemeral/trinhpn_uq/rsde
waitfree() { while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $1"; sleep 120; done; }
step() { need=$1; log=$2; shift 2; waitfree $need; echo "$(date -u +%H:%M) start $log"; "$@" > logs/$log.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; return $rc; }
step 2000 score_inv_mix $PY rsde_score.py inv $M --mem 0.02 --s 0.7 --iters 16
step 2000 score_inv_mix_n4 $PY rsde_score.py inv $M --mem 0.02 --s 0.7 --iters 16 --nsub 4
[ -f $R/score/$M.denmix.pt ] || step 2500 score_train_mix $PY rsde_score.py train $M --base mix --mem 0.03 || exit 1
[ -f $R/res/sm_orig.npz ] || step 4500 sm_orig $PY rsde_score.py run $M sm_orig ou:0.6 ou:0.7 ou:0.8 gm:0.7 sm:0.7+smz:1 sm:0.7 \
    sm:0.6+smm:1 sm:0.7+smm:1 sm:0.8+smm:1 sm:0.7+smm:1+smn:4 sm:0.7+smm:2 sm:0.7+smm:1+sms:0.5 \
    --sets calB,test,v2,sketch,r,a,c --n 5000 --S 32 --bs 50 --mem 0.05
[ -f $R/res/sm_floor_orig.npz ] || RSDE_FLOOR=1e-6 step 4500 sm_floor_orig $PY rsde_score.py run $M sm_floor_orig ou:0.6 ou:0.7 ou:0.8 \
    --sets calB,test,v2,sketch,r,a,c --n 5000 --S 32 --bs 50 --mem 0.05
echo "$(date -u +%H:%M) lane done"
