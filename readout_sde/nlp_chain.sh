#!/bin/bash
# check -> fit -> run of the thermalized readout on RoBERTa-large-MNLI (GPU given as $1)
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd /home/ai4life/trinhpn/uq/readout_sde
$PY rsde_nlp.py check > logs/nlp_check.log 2>&1 || exit 1
[ -f /ephemeral/trinhpn_uq/rsde/stats/roberta_large_mnli.pt ] || $PY rsde_nlp.py fit > logs/nlp_fit.log 2>&1 || exit 1
$PY rsde_nlp.py run nlp_roberta lla mcd:0.1:8 ou:0.2 ou:0.3 ou:0.4 ou:0.5 ou:0.6 ou:0.7 ou:0.8 opt:2.0 opt:2.5 opt:3.7 Gam:2.5 --S 32 --n 10000 --bs 64 --mem 0.08 > logs/nlp_roberta.log 2>&1
