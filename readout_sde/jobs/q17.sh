#!/bin/bash
# 2026-12-17: rerun of the two N = 48 runs of jobs/q16.sh that ran out of memory at batch 50 (cap 7.92 GiB; the K/V cache and the
# 48 block copies grow with N). Same configs, batch 25. One job per call: q17.sh GPU tag model cfg...
GPU=$1; tag=$2; m=$3; shift 3; NEED=8500; MEM=0.10; BS=25
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd /home/ai4life/trinhpn/uq/readout_sde; R=/ephemeral/trinhpn_uq/rsde
[ -f $R/res/$tag.npz ] && { echo "skip $tag (result exists)"; exit 0; }
while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$NEED" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $NEED"; sleep 60; done
echo "$(date -u +%H:%M) start $tag ($m) on GPU $GPU"; $PY rsde_flow.py run $m $tag "$@" --S 32 --bs $BS --mem $MEM > logs/$tag.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $tag rc=$rc"
