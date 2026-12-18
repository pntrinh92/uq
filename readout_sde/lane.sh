#!/bin/bash
# usage: lane.sh GPU MODEL:TAG ...   (runs the readout-SDE benchmark for each model in turn)
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; shift
CFG="ou:0.4 ou:0.5 ou:0.6 ou:0.5+boot:0.3 add:0.5 shr:0.5 jump:0.1 flip ou:0.5+flip mcd:0.1:8"
for mt in "$@"; do m=${mt%%:*}; t=${mt##*:}; $PY rsde.py $m $t $CFG --S 64 > logs/$t.log 2>&1; done
