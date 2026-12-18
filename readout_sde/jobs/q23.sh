#!/bin/bash
# 2026-12-17: 12 / 24 / 48 steps of the closed-form flow (exact_flow.py), 2,500 images per set; laws are fitted. GPU 6, cap 3.2 GiB.
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 OMP_NUM_THREADS=8 EXACT_ITERS=5
cd /home/ai4life/trinhpn/uq/readout_sde
step() { log=$1; shift; echo "$(date -u +%H:%M) start $log"; "$@" > logs/$log.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; return $rc; }
for m in 1 2 4; do step ex_m$m $PY exact_flow.py run exact:$m ex_m$m Gam:2.45 Gam:3.70 opt:2.45 opt:3.70 opt:5 --S 32 --bs 50 --n 2500 --mem 0.04; done
echo "$(date -u +%H:%M) lane q23 done"
