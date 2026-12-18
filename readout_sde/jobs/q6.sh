#!/bin/bash
# 2026-12-16: remaining runs of the thermalized-readout plan, one at a time on GPU $1 (registered: GPUs 1 and 5, <= 40 GiB ours).
# Before each job: wait until the card has >= NEED MiB free (no kills; other people's jobs fill these cards).
GPU=${1:-5}; NEED=${NEED:-8000}; MEM=${MEM:-0.08}; BS=${BS:-50}
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd /home/ai4life/trinhpn/uq/readout_sde
OODS="calB,test,ninco,ssb_hard,inaturalist,openimage_o,textures,imagenet_o,dtd"
SW="flip lla mcd:0.01:8 ou:0.3 ou:0.4 ou:0.5 ou:0.6 ou:0.7 ou:0.8 ou:0.9 gm:0.6 ou:0.5+flip ou:0.6+flip ou:0.7+flip"
ABL="ou:0.6 ou:0.7 add:0.1 add:0.2 add:0.3 add:0.4 add:0.5 add:0.7 shr:0.3 shr:0.5 shr:0.7 shr:0.9"
SCHED="Gam:1.5 opt:1.5 Gam:1.5:3,6,9 Gam:1.5:6 Gam:2.0 opt:2.0 Gam:2.0:3,6,9 Gam:2.0:6 Gam:2.5 opt:2.5 Gam:2.5:3,6,9 Gam:2.5:6 Gam:3.0 opt:3.0 Gam:3.0:3,6,9 Gam:3.0:6 Gam:3.7 opt:3.7 Gam:3.7:3,6,9 Gam:3.7:6 Gam:5.0 opt:5.0 Gam:5.0:3,6,9 Gam:5.0:6"
B=vit_base_patch16_224.orig_in21k_ft_in1k; S=vit_small_patch16_224.augreg_in21k_ft_in1k; L=vit_large_patch16_224.augreg_in21k_ft_in1k
waitfree() { while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$NEED" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $NEED"; sleep 120; done; }
run() { tag=$1; shift; [ -f /ephemeral/trinhpn_uq/rsde/res/$tag.npz ] || [ -f /ephemeral/trinhpn_uq/rsde/res/$tag.npy ] && { echo "skip $tag (result exists)"; return; }
  waitfree; echo "$(date -u +%H:%M) start $tag"; "$@" > logs/$tag.log 2>&1; echo "$(date -u +%H:%M) end $tag rc=$?"; }
export OOD_SETS=ninco,ssb_hard,inaturalist,openimage_o,textures,imagenet_o,dtd
run ood_orig  $PY rsde2.py run $B ood_orig ou:0.7 opt:2.5 --sets $OODS --n 10000 --S 32 --bs $BS --mem $MEM
run dac_orig  $PY dac.py $B dac_orig 0.7 --n 5000 --S 32 --bs $BS --mem $MEM
run sw_deit3b $PY rsde2.py run deit3_base_patch16_224.fb_in22k_ft_in1k sw_deit3b $SW --S 32 --bs $BS --mem $MEM
run abl_vits  $PY rsde2.py run $S abl_vits $ABL --sets calB,test,v2,sketch,r,a,c --n 5000 --S 32 --bs $BS --mem $MEM
run ood_vitl  $PY rsde2.py run $L ood_vitl ou:0.5 --sets $OODS --n 10000 --S 32 --bs $BS --mem $MEM
run ood_vits  $PY rsde2.py run $S ood_vits ou:0.6 --sets $OODS --n 10000 --S 32 --bs $BS --mem $MEM
run dac_vits  $PY dac.py $S dac_vits 0.6 --n 5000 --S 32 --bs $BS --mem $MEM
run dac_vitl  $PY dac.py $L dac_vitl 0.5 --n 5000 --S 32 --bs $BS --mem $MEM
run sched_vits $PY rsde2.py run $S sched_vits $SCHED --sets calB,test,v2,sketch,r,a,c --n 5000 --S 32 --bs $BS --mem $MEM
run sw_clipb  $PY rsde2.py run vit_base_patch16_clip_224.openai_ft_in1k sw_clipb $SW --S 32 --bs $BS --mem $MEM
run sw_augreg $PY rsde2.py run vit_base_patch16_224.augreg_in21k_ft_in1k sw_augreg $SW --S 32 --bs $BS --mem $MEM
run sw_augreg2 $PY rsde2.py run vit_base_patch16_224.augreg2_in21k_ft_in1k sw_augreg2 $SW --S 32 --bs $BS --mem $MEM
echo "$(date -u +%H:%M) QUEUE DONE"
