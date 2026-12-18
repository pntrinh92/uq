#!/bin/bash
# fair MC-dropout baseline: smaller dropout rates (0.1 broke augreg / augreg2 / DeiT); new tags, nothing overwritten
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; shift
for mt in "$@"; do m=${mt%%:*}; t=${mt##*:}; $PY rsde.py $m mcd_$t mcd:0.01:8 mcd:0.03:8 mcd:0.05:8 --S 64 > logs/mcd_$t.log 2>&1; done
