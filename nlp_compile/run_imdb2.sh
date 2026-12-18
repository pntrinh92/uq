#!/bin/bash
# usage: GPU=7 FLOW_LOSS=.. FLOW_TAG=.. FLOW_DEPTH=.. FLOW_OPT=.. bash run_imdb2.sh <seed>   (retries training on CUDA OOM)
# 2026-12-10 night: GPU=auto picks whichever of GPUs 2 and 5 has more free memory, at each attempt; training is retried up to TRAIN_TRIES (90) times, eval 30.
export CUDA_VISIBLE_DEVICES=${GPU:-2} WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TMPDIR=/ephemeral/trinhpn_uq/tmp
PY=/ephemeral/trinhpn_uq/envs/director/bin/python
S=$1; L0=${FLOW_LOSS:-ours}; if [ "$L0" = ours ]; then D0=ours_d${FLOW_DEPTH:-1}; else D0=${L0}_d${FLOW_DEPTH:-1}; fi; TAG=${FLOW_TAG:-$D0}
L=/data/trinhpn/uq_nlp/imdb/logs; mkdir -p $L; LOG=$L/${TAG}_s${S}.log
cd /home/ai4life/trinhpn/uq/nlp_compile
pick() {   # GPU=auto: the GPU among $GPU_CHOICES (default "2", the lab registration of 12-12) with the most free memory
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
    awk -F', ' -v c=" ${GPU_CHOICES:-2} " 'index(c, " " $1 " ") && $2 > m {m = $2; g = $1} END {print g}'
}
run() {   # run <mode> <tries>: retries on CUDA OOM / cuBLAS allocation failures (the cards are shared), every 120 s
  for a in $(seq 1 $2); do
    if [ "${GPU:-}" = auto ]; then export CUDA_VISIBLE_DEVICES=$(pick); fi
    echo "### $1 attempt $a $(date -u) GPU $CUDA_VISIBLE_DEVICES" >> $LOG
    if $PY compile_imdb.py $1 $S >> $LOG 2>&1; then return 0; fi
    grep -q "OutOfMemoryError\|out of memory\|CUBLAS_STATUS_ALLOC_FAILED" <(tail -8 $LOG) || return 1
    sleep 120
  done
  return 1
}
if run train ${TRAIN_TRIES:-90} && run eval 30; then echo "IMDB_${TAG}_s${S}_DONE" >> $LOG; else echo "IMDB_${TAG}_s${S}_FAILED" >> $LOG; fi
