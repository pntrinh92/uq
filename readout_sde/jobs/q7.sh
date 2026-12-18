#!/bin/bash
# 2026-12-16: extra lanes on GPUs 6 and 7 (user: "còn con 6,7 trống ... b chạy đi"). Usage: q7.sh GPU
# Jobs taken over from jobs/q6.sh (GPU 5) carry a placeholder file res/<tag>.<other ext> so that q6.sh, which skips a tag
# when res/<tag>.npz or res/<tag>.npy exists, does not run them twice. The placeholder is removed when the job ends.
GPU=$1; MEM=${MEM:-0.08}; BS=${BS:-50}; NEED=${NEED:-8000}
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OOD_SETS=ninco,ssb_hard,inaturalist,openimage_o,textures,imagenet_o,dtd
cd /home/ai4life/trinhpn/uq/readout_sde; R=/ephemeral/trinhpn_uq/rsde/res
OODS="calB,test,ninco,ssb_hard,inaturalist,openimage_o,textures,imagenet_o,dtd"
SW="flip lla mcd:0.01:8 ou:0.3 ou:0.4 ou:0.5 ou:0.6 ou:0.7 ou:0.8 ou:0.9 gm:0.6 ou:0.5+flip ou:0.6+flip ou:0.7+flip"
SCHED="Gam:1.5 opt:1.5 Gam:1.5:3,6,9 Gam:1.5:6 Gam:2.0 opt:2.0 Gam:2.0:3,6,9 Gam:2.0:6 Gam:2.5 opt:2.5 Gam:2.5:3,6,9 Gam:2.5:6 Gam:3.0 opt:3.0 Gam:3.0:3,6,9 Gam:3.0:6 Gam:3.7 opt:3.7 Gam:3.7:3,6,9 Gam:3.7:6 Gam:5.0 opt:5.0 Gam:5.0:3,6,9 Gam:5.0:6"
SCHED_L="Gam:1.5 opt:1.5 Gam:1.5:6,12,18 Gam:1.5:12 Gam:2.0 opt:2.0 Gam:2.0:6,12,18 Gam:2.0:12 Gam:2.5 opt:2.5 Gam:2.5:6,12,18 Gam:2.5:12 Gam:3.0 opt:3.0 Gam:3.0:6,12,18 Gam:3.0:12 Gam:3.7 opt:3.7 Gam:3.7:6,12,18 Gam:3.7:12 Gam:5.0 opt:5.0 Gam:5.0:6,12,18 Gam:5.0:12"
S=vit_small_patch16_224.augreg_in21k_ft_in1k; L=vit_large_patch16_224.augreg_in21k_ft_in1k
waitfree() { while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$NEED" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $NEED"; sleep 120; done; }
run() { tag=$1; ext=$2; shift 2; ph=$R/$tag.$([ "$ext" = npz ] && echo npy || echo npz)   # ext = extension of the real result
  if [ -f $R/$tag.$ext ]; then echo "skip $tag (result exists)"; rm -f $ph; return; fi
  [ "$ext" = npz ] && [ -f $R/$tag.npy ] && ! grep -q "^placeholder" $R/$tag.npy 2>/dev/null && { echo "skip $tag (unexpected $R/$tag.npy)"; return; }
  echo "placeholder: q7.sh lane GPU $GPU runs $tag ($(date -u +%F' '%H:%M)); removed when it ends" > $ph
  waitfree; echo "$(date -u +%H:%M) start $tag"; "$@" > logs/$tag.log 2>&1; rc=$?; rm -f $ph; echo "$(date -u +%H:%M) end $tag rc=$rc"; }
case $GPU in
  6) run ood_vits npz $PY rsde2.py run $S ood_vits ou:0.6 --sets $OODS --n 10000 --S 32 --bs $BS --mem $MEM
     run dac_vits npy $PY dac.py $S dac_vits 0.6 --n 5000 --S 32 --bs $BS --mem $MEM
     run sched_vits npz $PY rsde2.py run $S sched_vits $SCHED --sets calB,test,v2,sketch,r,a,c --n 5000 --S 32 --bs $BS --mem $MEM
     run sw_clipb npz $PY rsde2.py run vit_base_patch16_clip_224.openai_ft_in1k sw_clipb $SW --S 32 --bs $BS --mem $MEM
     run sw_deit_f8 npz $PY rsde2.py run deit_base_patch16_224.fb_in1k sw_deit_f8 ou:0.8+flip --S 32 --bs $BS --mem $MEM ;;
  7) run ood_vitl npz $PY rsde2.py run $L ood_vitl ou:0.5 --sets $OODS --n 10000 --S 32 --bs $BS --mem $MEM
     run dac_vitl npy $PY dac.py $L dac_vitl 0.5 --n 5000 --S 32 --bs $BS --mem $MEM
     run sw_augreg2 npz $PY rsde2.py run vit_base_patch16_224.augreg2_in21k_ft_in1k sw_augreg2 $SW --S 32 --bs $BS --mem $MEM
     run sched_vitl npz $PY rsde2.py run $L sched_vitl $SCHED_L --sets calB,test,v2,sketch,r,a,c --n 5000 --S 32 --bs $BS --mem $MEM ;;
esac
echo "$(date -u +%H:%M) LANE $GPU DONE"
