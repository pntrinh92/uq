#!/bin/bash
# 2026-12-17: second stage: readout compile with labels on top of the FM-compiled network r6 (and, as a control, on the no-FM network r2). q36.sh GPU
export CUDA_VISIBLE_DEVICES=$1; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib3.sh; D=/ephemeral/trinhpn_uq/rsde/rc
for it in r6A=cf:in_r6_fmfix_dp:12 r2A=cf:in_r2_sd:12; do t=${it%%=*}; m=${it#*=}
  [ -f $D/$t.pt ] || step 8300 rc_${t}_train $PY readout_compile.py train $t --model $m --arms B_ce,D_ce,En_ce --steps 5000 --batch 128 --mem 0.085 || exit 1
  [ -f $D/${t}_laws.pt ] || step 5200 rc_${t}_fit $PY readout_compile.py fit $t --mem 0.045 || exit 1
  step 5200 rc_${t}_eval $PY readout_compile.py eval $t --mem 0.045 --bs 20 --n 5000; done
echo "$(date -u +%H:%M) lane q36 done"
