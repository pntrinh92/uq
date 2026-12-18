#!/usr/bin/env bash
# ImageNet controls for depth straightening (2026-12-11). Same recipe as run_experts_imagenet.sh 12 (E12 interp, 30k
# AdamW steps, FM 32 + rollout 64 images, KL 0.1, no labels), with the switch under test exported by the caller:
#   R1 (zero-param straightening)  COMPILE_NO_ADA=1                                   bash run_controls_imagenet.sh in_r1_noada
#   R2 (noisy self-distillation)   COMPILE_NO_ADA=1 COMPILE_DROPPATH=0.1 COMPILE_NO_FM=1  bash run_controls_imagenet.sh in_r2_sd
#   seeds of E12i (12-11)          COMPILE_SEED=1                                     bash run_controls_imagenet.sh e12i_s1
#   labelled fine-tune baseline    COMPILE_NO_FM=1 COMPILE_LAM_CE=1 (FM -> label CE)  bash run_controls_imagenet.sh in_ce
# Checkpoints go to /data/trinhpn/uq_ckpt/imagenet (/ephemeral is full). Afterwards: resolution_eval at 12/24 Euler
# steps (10k test, calB, 20k shift, OOD) and temperature-scaled comparison with the teacher and ode_exp12i (in_e12i).
set -uo pipefail
cd "$(dirname "$0")"
source /ephemeral/trinhpn_uq/env.sh
TAG=${1:?usage: run_controls_imagenet.sh <tag> [steps (30000)]}
STEPS=${2:-30000}
export UQ_CKPT_DIR=/data/trinhpn/uq_ckpt/imagenet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LADDER=imagenet COMPILE_FROM=0 COMPILE_EXPERTS=12
export COMPILE_EXPERT_INTERP=1 COMPILE_TAG=$TAG COMPILE_INIT= COMPILE_ADAPTER_RANK=0
export COMPILE_DATA=train,train2,train3a,train3b,train3c COMPILE_LR=1e-4 COMPILE_ROLLOUT_START=0 COMPILE_LAM_KL=0.1
export COMPILE_LAM_CE=${COMPILE_LAM_CE:-0} COMPILE_ROLL_BATCH=64 COMPILE_ROLL_CKPT=1 COMPILE_SNAPSHOTS=10000,20000
export COMPILE_MIN_FREE_MB=${COMPILE_MIN_FREE_MB:-9000}
LOGS=/data/trinhpn/uq_logs/imagenet
mkdir -p "$LOGS" "$UQ_CKPT_DIR"
echo "[$(date -u +%H:%M)] $TAG: NO_ADA=${COMPILE_NO_ADA:-0} DROPPATH=${COMPILE_DROPPATH:-0} NO_FM=${COMPILE_NO_FM:-0} SEED=${COMPILE_SEED:-0} LAM_CE=$COMPILE_LAM_CE"

retry_gpu() {   # retry_gpu <log name> <budget MiB> <command...>   (training resumes from its state file)
  local name=$1 need=$2; shift 2
  for attempt in $(seq 1 300); do
    bash ../budget_wait.sh "$need"
    echo "[$(date +%H:%M:%S)] $name attempt $attempt" | tee -a "$LOGS/$name.log"
    NUM_THREADS=8 "$@" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$LOGS/$name.log"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then echo "[$(date +%H:%M:%S)] $name OK"; return 0; fi
    if tail -n 40 "$LOGS/$name.log" | grep -qE "OutOfMemoryError|no GPU with|CUDA error: out of memory"; then
      echo "[$(date +%H:%M:%S)] $name: GPU memory busy, retrying in 120 s"; sleep 120
    else
      echo "[$(date +%H:%M:%S)] $name FAILED (rc=$rc), see $LOGS/$name.log"; return 1
    fi
  done
  return 1
}

retry_gpu "train_$TAG" 9000 $PY compile_flow.py train $STEPS || { echo "CONTROL_${TAG}_FAILED"; exit 1; }
cd ../colaflow_pilots
RE_MIN_FREE_MB=5000 retry_gpu "reseval_$TAG" 4500 $PY resolution_eval.py "$UQ_CKPT_DIR/${TAG}_flownet.pt" "$TAG" 12,24 \
  || { echo "CONTROL_${TAG}_FAILED"; exit 1; }
$PY resolution_eval.py --analyze "$TAG" 2>&1 | grep -v -i warn | tee -a "$LOGS/reseval_$TAG.log"
$PY ts_compare.py in_e12i "$TAG" 2>&1 | grep -v -i warn | tee -a "$LOGS/reseval_$TAG.log"
echo "CONTROL_${TAG}_DONE"
