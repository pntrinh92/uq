#!/bin/bash
# 2026-12-17: after jobs/q17.sh has finished fl_r1ms_48 (pid $1): (1) fl_init_48 (moved here from GPU 6); (2) MC dropout rates below
# .01 for the backbones whose calB-best rate was the lower edge of the q15 grid. Stage 2 only where a new rate wins on calB. GPU 5.
while kill -0 $1 2>/dev/null; do sleep 10; done
cd /home/ai4life/trinhpn/uq/readout_sde; bash jobs/q17.sh 5 fl_init_48 flow:e12i_init:48 Gam:2.45 Gam:3.70
GPU=5; source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1 RSDE_MCD_ATTN=1
R=/ephemeral/trinhpn_uq/rsde; GRID="mcd:0.002:8 mcd:0.005:8"
waitfree() { while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$1" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $1"; sleep 60; done; }
step() { need=$1; log=$2; shift 2; waitfree $need; echo "$(date -u +%H:%M) start $log"; "$@" > logs/$log.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; return $rc; }
sweep() { t=$1; m=$2; mem=$3; need=$4
  [ -f $R/res/mcdlow_$t.npz ] || step $need mcdlow_$t $PY rsde_score.py run $m mcdlow_$t $GRID --sets calB --S 32 --bs 50 --mem $mem || return
  p=$($PY -c "
import numpy as np
v = {}
for f in ['mcdcal', 'mcdlow']:
    z = np.load('$R/res/' + f + '_$t.npz')
    for c in z['cfgs']:
        if c.startswith('mcd') or c == 'base': v[str(c)] = float(z[c + '|calB|nll_ts'].mean())
print(min(v, key=lambda x: (v[x], x)))")
  echo "$(date -u +%H:%M) $t: calB-best $p"
  case $p in mcd:0.002:8|mcd:0.005:8) [ -f $R/res/mcda2_$t.npz ] || step $need mcda2_$t $PY rsde_score.py run $m mcda2_$t $p --sets calB,test,v2,sketch,r,a,c --S 32 --bs 50 --mem $mem;; esac; }
sweep deit    deit_base_patch16_224.fb_in1k               0.06 5500
sweep augreg  vit_base_patch16_224.augreg_in21k_ft_in1k   0.06 5500
sweep augreg2 vit_base_patch16_224.augreg2_in21k_ft_in1k  0.06 5500
sweep clipb   vit_base_patch16_clip_224.openai_ft_in1k    0.06 5500
sweep deit3b  deit3_base_patch16_224.fb_in22k_ft_in1k     0.06 5500
sweep vits    vit_small_patch16_224.augreg_in21k_ft_in1k  0.05 4500
sweep vitl    vit_large_patch16_224.augreg_in21k_ft_in1k  0.09 7800
echo "$(date -u +%H:%M) lane q18 done"
