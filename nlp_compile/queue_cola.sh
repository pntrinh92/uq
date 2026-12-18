#!/bin/bash
# 1) builds the ELMo activation cache (GPU 7), 2) waits for the three IMDB runs on GPU 7, 3) starts CoLA seeds 0-4 there.
export CUDA_VISIBLE_DEVICES=2 WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TMPDIR=/ephemeral/trinhpn_uq/tmp
L=/data/trinhpn/uq_nlp/cola/logs; mkdir -p $L
cd /home/ai4life/trinhpn/uq/nlp_compile
/ephemeral/trinhpn_uq/envs/cola/bin/python compile_cola.py cache 0 >> $L/cache.log 2>&1
grep -q CACHE_DONE $L/cache.log || { echo CACHE_FAILED >> $L/cache.log; exit 1; }
I=/data/trinhpn/uq_nlp/imdb/logs
until grep -q "_DONE\|_FAILED" $I/end_d1_s0.log && grep -q "_DONE\|_FAILED" $I/fmend_d1_s0.log && grep -q "_DONE\|_FAILED" $I/ours_d1_s0.log; do sleep 60; done
for s in 0 1 2 3 4; do tmux new-window -d -t pnt -n cola_d1_s$s "GPU=7 bash run_cola.sh $s"; sleep 5; done
echo QUEUE_COLA_LAUNCHED >> $L/cache.log
