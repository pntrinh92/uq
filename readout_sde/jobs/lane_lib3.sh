# job lanes with one launch at a time per GPU (2026-12-17): wait for free memory under a lock, hold the lock until the program has taken its memory,
# retry after an out-of-memory error, never touch other processes
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_DISABLE_IMPLICIT_TOKEN=1 OMP_NUM_THREADS=8
cd /home/ai4life/trinhpn/uq/readout_sde
free_mib() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits; }
# step NEED_MIB log cmd ...   (GPU = $CUDA_VISIBLE_DEVICES); NEED should be the program's cap plus 1.5 GB for the other users
step() { need=$1; log=$2; shift 2
  for try in 1 2 3 4 5 6 7 8; do
    exec 9> /ephemeral/trinhpn_uq/rsde/launch_gpu$CUDA_VISIBLE_DEVICES.lock
    while :; do flock 9; [ "$(free_mib $CUDA_VISIBLE_DEVICES)" -ge "$need" ] && break; flock -u 9; sleep 15; done
    echo "$(date -u +%H:%M) start $log (try $try)"; "$@" > logs/$log.log 2>&1 9>&- & pid=$!; sleep ${HOLD:-50}; flock -u 9
    wait $pid; rc=$?; echo "$(date -u +%H:%M) end $log rc=$rc"; [ $rc -eq 0 ] && return 0
    grep -q "OutOfMemory\|out of memory" logs/$log.log || return $rc; sleep 45
  done; return 1; }
