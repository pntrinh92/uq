# helpers for the job lanes (2026-12-17): wait for free memory, retry after an out-of-memory error, never touch other processes
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_DISABLE_IMPLICIT_TOKEN=1 OMP_NUM_THREADS=8
cd /home/ai4life/trinhpn/uq/readout_sde
free_mib() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits; }
# step NEED_MIB log cmd ...   (GPU = $CUDA_VISIBLE_DEVICES)
step() { need=$1; log=$2; shift 2
  for try in 1 2 3 4 5 6; do
    while [ "$(free_mib $CUDA_VISIBLE_DEVICES)" -lt "$need" ]; do sleep 20; done
    echo "$(date -u +%H:%M) start $log (try $try)"; "$@" > logs/$log.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; [ $rc -eq 0 ] && return 0
    grep -q "OutOfMemory\|out of memory" logs/$log.log || return $rc; sleep 45
  done; return 1; }
