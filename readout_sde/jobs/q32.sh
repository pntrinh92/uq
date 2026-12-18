#!/bin/bash
# 2026-12-17: the thermostat on finer grids with the clock held inside a block: FM fixed clock (r6), no FM (r2), the network itself (e12i_init = its 12 blocks).
# Same total rates for 12 / 24 / 48 steps. q32.sh GPU
export CUDA_VISIBLE_DEVICES=$1; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib2.sh; S=/ephemeral/trinhpn_uq/rsde
run() { [ -f $S/res/$2.npz ] || step 5200 $2 $PY compile_eval.py run $1 $2 flip Gam:1.58 Gam:2.45 opt:1.58 opt:2.45 opt:3.70 --S 32 --bs $3 --n 2500 --mem 0.046; }
[ -f "$S/stats/cf_in_r6_fmfix_dp_N24_fix.pt" ] || CF_MEM=0.045 FIT_BS=50 step 5200 fit_fix24 $PY compile_eval.py fit cf:in_r6_fmfix_dp:24:fix cf:in_r2_sd:24:fix cf:e12i_init:24:fix || exit 1
run cf:in_r6_fmfix_dp:12 fx_r6_12 40; run cf:in_r2_sd:12 fx_r2_12 40; run cf:in_r6_fmfix_dp:24:fix fx_r6_24 25; run cf:in_r2_sd:24:fix fx_r2_24 25; run cf:e12i_init:24:fix fx_net_24 25
[ -f "$S/stats/cf_in_r6_fmfix_dp_N48_fix.pt" ] || CF_MEM=0.045 FIT_BS=50 step 5200 fit_fix48 $PY compile_eval.py fit cf:in_r6_fmfix_dp:48:fix || exit 1
run cf:in_r6_fmfix_dp:48:fix fx_r6_48 12
echo "$(date -u +%H:%M) lane q32 done"
