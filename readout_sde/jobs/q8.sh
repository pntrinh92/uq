#!/bin/bash
# 2026-12-16: sched_vitl (killed on GPU 7 at 14:36) on GPU 6 after the q7.sh GPU 6 lane (pid $1) has exited.
WAIT=$1; GPU=6; NEED=9500; MEM=0.10; BS=50
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd /home/ai4life/trinhpn/uq/readout_sde
while kill -0 $WAIT 2>/dev/null; do sleep 60; done
while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$NEED" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $NEED"; sleep 120; done
SCHED_L="Gam:1.5 opt:1.5 Gam:1.5:6,12,18 Gam:1.5:12 Gam:2.0 opt:2.0 Gam:2.0:6,12,18 Gam:2.0:12 Gam:2.5 opt:2.5 Gam:2.5:6,12,18 Gam:2.5:12 Gam:3.0 opt:3.0 Gam:3.0:6,12,18 Gam:3.0:12 Gam:3.7 opt:3.7 Gam:3.7:6,12,18 Gam:3.7:12 Gam:5.0 opt:5.0 Gam:5.0:6,12,18 Gam:5.0:12"
[ -f /ephemeral/trinhpn_uq/rsde/res/sched_vitl.npz ] && { echo "skip sched_vitl (result exists)"; exit 0; }
echo "$(date -u +%H:%M) start sched_vitl"
$PY rsde2.py run vit_large_patch16_224.augreg_in21k_ft_in1k sched_vitl $SCHED_L --sets calB,test,v2,sketch,r,a,c --n 5000 --S 32 --bs $BS --mem $MEM > logs/sched_vitl.log 2>&1
echo "$(date -u +%H:%M) end sched_vitl rc=$?"
