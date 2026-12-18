#!/bin/bash
# 2026-12-17: the 12 / 24 / 48-step test on the closed-form flow (exact_flow.py; no compile error). 2,500 images per set, GPU 6, cap 3.2 GiB.
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 OMP_NUM_THREADS=8 EXACT_ITERS=5
cd /home/ai4life/trinhpn/uq/readout_sde
for m in 1 2 4; do
  echo "$(date -u +%H:%M) start exact m=$m"; $PY exact_flow.py run exact:$m ex_m$m Gam:2.45 Gam:3.70 opt:2.45 opt:3.70 opt:5 --S 32 --bs 50 --n 2500 --mem 0.04 > logs/ex_m$m.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end exact m=$m rc=$rc"
done
