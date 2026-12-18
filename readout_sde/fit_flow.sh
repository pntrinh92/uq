#!/bin/bash
# fit the per-step training laws of the compiled flows (rsde_flow.py) on GPU $1
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
FIT_BS=200 $PY rsde_flow.py fit flow:in_r1_noada:12 flow:r1_ms:12 flow:in_r2_sd:12 flow:r1_ms:24 flow:e12i_init:24 > logs/flow_fit_a.log 2>&1
FIT_BS=200 $PY rsde_flow.py fit flow:r1_ms:48 flow:e12i_init:48 > logs/flow_fit_b.log 2>&1
