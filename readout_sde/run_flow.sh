#!/bin/bash
# usage: run_flow.sh GPU MEM BS MODEL:TAG:CFGSET ...   thermalized readout on compiled flows (rsde_flow.py); waits for each stats file
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1; MEM=$2; BS=$3; shift 3
MAIN="flip lla mcd:0.01:8 ou:0.4 ou:0.5 ou:0.6 ou:0.7 ou:0.8 ou:0.9 opt:2.45 opt:3.70 ou:0.6+flip ou:0.7+flip"
REFINE="flip Gam:1.58 Gam:2.45 Gam:3.70 Gam:5.62 opt:2.45 opt:3.70"
INIT="Gam:2.45 Gam:3.70"
for mtc in "$@"; do
  IFS=: read -r _ ck N tag set <<< "$mtc"; m="flow:$ck:$N"; st=/ephemeral/trinhpn_uq/rsde/stats/flow_${ck}_N${N}.pt
  case $set in main) CFG=$MAIN;; refine) CFG=$REFINE;; init) CFG=$INIT;; esac
  while [ ! -f $st ]; do sleep 60; done; sleep 30
  echo "$(date +%H:%M) start $tag ($m, $set)"
  $PY rsde_flow.py run $m $tag $CFG --S 32 --bs $BS --mem $MEM > logs/$tag.log 2>&1
  echo "$(date +%H:%M) end $tag rc=$?"
done
