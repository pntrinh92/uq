#!/bin/bash
export CUDA_VISIBLE_DEVICES=${GPU:-2} WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TMPDIR=/ephemeral/trinhpn_uq/tmp
PY=/ephemeral/trinhpn_uq/envs/director/bin/python
cd /home/ai4life/trinhpn/uq/nlp_compile
FLOW_SMOKE=1 $PY compile_imdb.py train 0 && FLOW_SMOKE=1 $PY compile_imdb.py eval 0 && echo SMOKE_OK
