#!/bin/bash
# 2026-12-17: training laws of every compiled checkpoint that was never combined with the thermostat. GPU 5, cap 14 GB, two passes.
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 OMP_NUM_THREADS=8 CF_MEM=0.17 FIT_BS=200
cd /home/ai4life/trinhpn/uq/readout_sde
step() { log=$1; shift; echo "$(date -u +%H:%M) start $log"; "$@" > logs/$log.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; return $rc; }
step fit_cf1 $PY compile_eval.py fit cf:in_r6_fmfix_dp:12 cf:in_r3_fmdp:12 cf:sdeA_r1:12 cf:sdeB_r1_dp:12 cf:sdeC_r1_nofm:12 cf:sdeD_vit_nofm:12 cf:sdeF_r1_bma:12 cf:in_r4_plain:12 cf:sdeB_r1_dp+sdeF_r1_bma:12
step fit_cf2 $PY compile_eval.py fit cf:in_r1_noada_step10000:12 cf:in_r2_sd_step10000:12 cf:in_r3_fmdp_step10000:12 cf:in_r6_fmfix_dp_step10000:12 cf:r1_s1:12 cf:r2_s1:12 cf:in_r6_fmfix_dp+in_r2_sd:12
echo "$(date -u +%H:%M) lane q22 done"
