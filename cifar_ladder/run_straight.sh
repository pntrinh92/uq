#!/usr/bin/env bash
# Straight-flow compile of all 12 ViT-B/16 blocks (2026-12-06), after Gong et al., AAAI-24 "Layer Compression of Deep
# Networks with Straight Flows"; see compile_director.py (DIR_LOSS=straight*). Goal (the user's): accuracy comparable
# to the ViT at comparable FLOPs (2 Euler steps x 6 DiT blocks ~ 12 ViT blocks); no compression needed.
#
# v1 (12-06, tag ode_straight, t ~ U(0, 1)) failed: the field read s_12 - s_0 off the interpolant (FM error 1.16 at
# t = 0, ~0.01 for t >= 0.25) and every rollout was at chance; its ReFlow stage was stopped. v2 pins half of the
# flow-matching samples at t = 0 and drops ReFlow (no use until stage 1 works; +0.3 points in the paper).
#
#   bash run_straight.sh <cifar10|cifar100> flow     # ode_straight0 (100 ep., DIRECTOR schedule, no labels)
#                                                    #   -> ode_straight0_kd (2-step KD: KL to the ViT + label CE,
#                                                    #      50 ep., cosine from 1e-4)
#   bash run_straight.sh <cifar10|cifar100> direct   # ode_kd_direct: the same 2-step KD from the ViT-block init, no
#                                                    #   flow stage, 150 ep. (= 100 + 50), cosine from 1e-3
#                                                    #   ("standard KD" baseline for the paper's claim)
# Each chain ends with colaflow_pilots/straight_eval.py on the 10k test images (all tags present, 1/2/3/4/6/12 steps).
# Checkpoints in /data/trinhpn/uq_ckpt/<ladder>, logs in /data/trinhpn/uq_logs/<ladder> (/ephemeral is full).
# Prints STRAIGHT_<ladder>_<chain>_DONE / _FAILED.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source /ephemeral/trinhpn_uq/env.sh
export LADDER=${1:?usage: run_straight.sh cifar10|cifar100 flow|direct}
CHAIN=${2:?usage: run_straight.sh cifar10|cifar100 flow|direct}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True COMPILE_FROM=0 COMPILE_DEPTH=6 COMPILE_ADAPTER_RANK=0
export COMPILE_DATA=train COMPILE_INIT="" DIR_CKPT_DIR=/data/trinhpn/uq_ckpt/$LADDER
LOGS=/data/trinhpn/uq_logs/$LADDER
CK=$DIR_CKPT_DIR
mkdir -p "$LOGS" "$CK"
cd "$HERE"

retry_gpu() {   # retry_gpu <log name> <command...>   (resumes from the state file after an OOM)
  local name=$1; shift
  for attempt in $(seq 1 300); do
    echo "[$(date +%H:%M:%S)] $LADDER $name attempt $attempt" | tee -a "$LOGS/$name.log"
    NUM_THREADS=8 "$@" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$LOGS/$name.log"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then echo "[$(date +%H:%M:%S)] $LADDER $name OK"; return 0; fi
    if tail -n 40 "$LOGS/$name.log" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
      echo "[$(date +%H:%M:%S)] $name: GPU memory busy, retrying in 120 s"; sleep 120
    else
      echo "[$(date +%H:%M:%S)] $name FAILED (rc=$rc), see $LOGS/$name.log"; return 1
    fi
  done
  return 1
}

stage() {   # stage <tag> <loss> [VAR=value ...]   (extra settings apply to this stage only)
  local tag=$1 loss=$2; shift 2
  retry_gpu "train_$tag" env COMPILE_TAG=$tag DIR_LOSS=$loss "$@" "$PY" compile_director.py train
}

ok=1
case $CHAIN in
  flow)
    stage ode_straight0 straight DIR_T0_FRAC=0.5 || ok=0
    if [ $ok = 1 ]; then
      stage ode_straight0_kd straight_kd DIR_INIT=$CK/ode_straight0_flownet.pt DIR_KD_STEPS=2 \
            DIR_SCHED=cosine DIR_LR_PEAK=1e-4 DIR_EPOCHS=50 || ok=0
    fi ;;
  direct)
    stage ode_kd_direct straight_kd DIR_KD_STEPS=2 DIR_SCHED=cosine DIR_LR_PEAK=1e-3 DIR_EPOCHS=150 || ok=0 ;;
  *) echo "unknown chain $CHAIN"; exit 2 ;;
esac
retry_gpu "eval_straight_$CHAIN" "$PY" ../colaflow_pilots/straight_eval.py \
  ode_straight ode_straight0 ode_straight0_kd ode_kd_direct ode_dset_ourloss || ok=0
if [ $ok = 1 ]; then echo "STRAIGHT_${LADDER}_${CHAIN}_DONE"; else echo "STRAIGHT_${LADDER}_${CHAIN}_FAILED"; fi
