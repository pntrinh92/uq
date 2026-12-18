#!/bin/bash
# 2026-12-16: MC dropout baseline done right: dropout on attention probabilities too (RSDE_MCD_ATTN=1, rsde_score.py) and
# the rate chosen on calB like every other hyperparameter. Stage 1: calB only, p in {.01,.03,.05,.1,.2,.3}, 8 samples;
# stage 2: the calB-best p on calB,test,v2,sketch,r,a,c, all images of the u8 cache (the images of the sw_* tables). GPU 6.
GPU=${GPU:-6}; source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1 RSDE_MCD_ATTN=1
cd /home/ai4life/trinhpn/uq/readout_sde; R=/ephemeral/trinhpn_uq/rsde; GRID="mcd:0.01:8 mcd:0.03:8 mcd:0.05:8 mcd:0.1:8 mcd:0.2:8 mcd:0.3:8"
waitfree() { while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $1"; sleep 120; done; }
step() { need=$1; log=$2; shift 2; waitfree $need; echo "$(date -u +%H:%M) start $log"; "$@" > logs/$log.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; return $rc; }
sweep() { t=$1; m=$2; mem=$3; need=$4
  [ -f $R/res/mcdcal_$t.npz ] || step $need mcdcal_$t $PY rsde_score.py run $m mcdcal_$t $GRID --sets calB --S 32 --bs 50 --mem $mem || return
  p=$($PY -c "import numpy as np; z = np.load('$R/res/mcdcal_$t.npz'); c = [x for x in z['cfgs'] if x.startswith('mcd')]; print(min(c, key=lambda x: (float(z[x + '|calB|nll_ts'].mean()), float(x.split(':')[1]))))")
  echo "$(date -u +%H:%M) $t: calB-best $p"
  [ -f $R/res/mcda_$t.npz ] || step $need mcda_$t $PY rsde_score.py run $m mcda_$t $p --sets calB,test,v2,sketch,r,a,c --S 32 --bs 50 --mem $mem; }
sweep orig    vit_base_patch16_224.orig_in21k_ft_in1k     0.06 5500
sweep deit    deit_base_patch16_224.fb_in1k               0.06 5500
sweep augreg  vit_base_patch16_224.augreg_in21k_ft_in1k   0.06 5500
sweep augreg2 vit_base_patch16_224.augreg2_in21k_ft_in1k  0.06 5500
sweep augreg_in1k vit_base_patch16_224.augreg_in1k        0.06 5500
sweep clipb   vit_base_patch16_clip_224.openai_ft_in1k    0.06 5500
sweep deit3b  deit3_base_patch16_224.fb_in22k_ft_in1k     0.06 5500
sweep vits    vit_small_patch16_224.augreg_in21k_ft_in1k  0.05 4500
sweep vitl    vit_large_patch16_224.augreg_in21k_ft_in1k  0.09 7800
sweep deit3l  deit3_large_patch16_224.fb_in22k_ft_in1k    0.09 7800
echo "$(date -u +%H:%M) lane done"
