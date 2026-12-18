#!/bin/bash
# usage: GPU=1 FLOW_TAG=.. FLOW_DEPTH=.. FLOW_OPT=.. bash run_imdb.sh <seed>
export CUDA_VISIBLE_DEVICES=${GPU:-2} WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TMPDIR=/ephemeral/trinhpn_uq/tmp
PY=/ephemeral/trinhpn_uq/envs/director/bin/python
S=$1; TAG=${FLOW_TAG:-ours_d${FLOW_DEPTH:-1}}
L=/data/trinhpn/uq_nlp/imdb/logs; mkdir -p $L
cd /home/ai4life/trinhpn/uq/nlp_compile
( $PY compile_imdb.py train $S && $PY compile_imdb.py eval $S && echo "IMDB_${TAG}_s${S}_DONE" || echo "IMDB_${TAG}_s${S}_FAILED" ) >> $L/${TAG}_s${S}.log 2>&1
