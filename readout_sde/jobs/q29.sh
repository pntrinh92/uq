#!/bin/bash
# 2026-12-17: laws and evaluation of the ten readout-compile arms (readout_compile.py, run A), small memory. q29.sh GPU TAG
export CUDA_VISIBLE_DEVICES=$1; TAG=$2; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib3.sh
[ -f /ephemeral/trinhpn_uq/rsde/rc/${TAG}_laws.pt ] || step 5200 rc_${TAG}_fit $PY readout_compile.py fit $TAG --mem 0.05 || exit 1
step 5200 rc_${TAG}_eval $PY readout_compile.py eval $TAG --mem 0.055 --bs 10 --n 5000
echo "$(date -u +%H:%M) lane q29 $TAG done"
