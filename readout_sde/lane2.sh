#!/bin/bash
# usage: lane2.sh GPU MEM BS MODEL:TAG ...   full sweep of the thermalized readout + baselines (rsde2.py), S = 32
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; MEM=$2; BS=$3; shift 3
CFG="flip lla mcd:0.01:8 ou:0.3 ou:0.4 ou:0.5 ou:0.6 ou:0.7 ou:0.8 ou:0.9 gm:0.6 ou:0.5+flip ou:0.6+flip ou:0.7+flip"
for mt in "$@"; do m=${mt%%:*}; t=${mt##*:}; $PY rsde2.py run $m sw_$t $CFG --S 32 --bs $BS --mem $MEM > logs/sw_$t.log 2>&1; done
