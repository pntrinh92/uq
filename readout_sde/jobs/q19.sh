#!/bin/bash
# 2026-12-17: after jobs/q18.sh (pid $1): (1) MC dropout on ViT-B orig at its calB-best rate with 32 passes (as many samples as the
# 32 particles of OU; jobs/q15.sh used 8); (2) OpenOOD for ViT-S and ViT-L with the optimal schedule of Thm 7 (so far ViT-B only). GPU 5.
while kill -0 $1 2>/dev/null; do sleep 20; done
GPU=5; source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd /home/ai4life/trinhpn/uq/readout_sde; R=/ephemeral/trinhpn_uq/rsde; OODS=calB,test,ninco,ssb_hard,inaturalist,openimage_o,textures,imagenet_o,dtd
waitfree() { while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $1"; sleep 60; done; }
step() { need=$1; log=$2; shift 2; [ -f $R/res/$log.npz ] && { echo "skip $log (result exists)"; return; }; waitfree $need; echo "$(date -u +%H:%M) start $log"; "$@" > logs/$log.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; }
echo "OOD sets: $OODS"
RSDE_MCD_ATTN=1 step 5500 mcda32_orig $PY rsde_score.py run vit_base_patch16_224.orig_in21k_ft_in1k mcda32_orig mcd:0.05:32 --sets calB,test,v2,sketch,r,a,c --S 32 --bs 50 --mem 0.06
step 5000 ood_vits_opt $PY rsde2.py run vit_small_patch16_224.augreg_in21k_ft_in1k ood_vits_opt opt:2.5 --sets $OODS --n 10000 --S 32 --bs 50 --mem 0.06
step 8500 ood_vitl_opt $PY rsde2.py run vit_large_patch16_224.augreg_in21k_ft_in1k ood_vitl_opt opt:2.5 opt:5 --sets $OODS --n 10000 --S 32 --bs 25 --mem 0.10
echo "$(date -u +%H:%M) lane q19 done"
