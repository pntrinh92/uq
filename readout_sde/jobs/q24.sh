#!/bin/bash
# 2026-12-17: perturbation geometry, no training: (1) scan of rho, b, s on the teacher, (2) gain of the same noise in 11 networks. GPU 5.
export CUDA_VISIBLE_DEVICES=5; source /home/ai4life/trinhpn/uq/readout_sde/jobs/lane_lib.sh
step 7000 geo_scan $PY perturb.py scan geo_scan vit_base_patch16_224.orig_in21k_ft_in1k --n 2500 --S 8 --bs 25 --mem 0.06
step 5000 geo_gain $PY perturb.py gain geo_gain vit_base_patch16_224.orig_in21k_ft_in1k=teacher cf:in_r1_noada:12="FM,clean(r1)" cf:r1_ms:12="FM,multi-step(r1_ms)" cf:in_r4_plain:12="noFM,clean(r4)" cf:in_r2_sd:12="noFM,drop-path(r2)" cf:in_r3_fmdp:12="FM,drop-path(r3)" cf:in_r6_fmfix_dp:12="FMfix,drop-path(r6)" cf:sdeA_r1:12="FM,OU-noise(sdeA)" cf:sdeC_r1_nofm:12="noFM,OU-noise(sdeC)" cf:sdeD_vit_nofm:12="noFM,OU-noise,ViT-init(sdeD)" cf:sdeF_r1_bma:12="FM,OU,dropout-target(sdeF)" --n 1000 --S 8 --bs 50 --mem 0.05
echo "$(date -u +%H:%M) lane q24 done"
