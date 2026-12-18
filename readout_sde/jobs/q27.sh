#!/bin/bash
# 2026-12-17: every compiled checkpoint with the thermostat off / on, 12 steps, 5,000 images per set, same settings for all networks.
# q27.sh GPU model:tag ...      settings fixed before any result was seen; the setting of a network is its lowest calB NLL.
export CUDA_VISIBLE_DEVICES=$1; shift; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib3.sh
for it in "$@"; do m=${it%%=*}; t=${it##*=}; [ -f /ephemeral/trinhpn_uq/rsde/res/$t.npz ] && continue
  step ${NEED:-5900} $t $PY compile_eval.py run $m $t flip ou:0.3 ou:0.4 ou:0.5 ou:0.6 ou:0.7 opt:1.58 opt:2.45 opt:3.70 ou:0.5+flip opt:2.45+flip --S 32 --bs 50 --n 5000 --mem ${MEM:-0.05}; done
echo "$(date -u +%H:%M) lane q27 done ($*)"
