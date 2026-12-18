#!/bin/bash
# 2026-12-16 16:45: copy of jobs/q9.sh moved from GPU 6 (waiting for memory) to GPU 5; rc logging fixed.
# 2026-12-16: does flow matching let the SDE do more? Same compiled field (CoDeS-ms, r1_ms) at N = 12 / 24 / 48 Euler steps with
# the thermostat at fixed total rate Gamma (Gam: uniform, opt: Theorem 7), plus the teacher's continuous completion WITHOUT
# compile (e12i_init) at 24 / 48. Runs on GPU 6 after jobs/q8.sh (pid $1) has exited. Logs logs/fl_*.log, lane log logs/queue_q9.out.
GPU=${GPU:-5}; NEED=9000; MEM=0.10; BS=50
source /ephemeral/trinhpn_uq/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd /home/ai4life/trinhpn/uq/readout_sde; R=/ephemeral/trinhpn_uq/rsde; ST=$R/stats
MAIN="flip lla mcd:0.01:8 ou:0.4 ou:0.5 ou:0.6 ou:0.7 ou:0.8 ou:0.9 opt:2.45 opt:3.70 ou:0.6+flip ou:0.7+flip"
REFINE="flip Gam:1.58 Gam:2.45 Gam:3.70 Gam:5.62 opt:2.45 opt:3.70"
INIT="Gam:2.45 Gam:3.70"
waitfree() { while :; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge "$NEED" ] && break; echo "$(date -u +%H:%M) waiting: GPU $GPU free $f MiB < $NEED"; sleep 120; done; }
run() { tag=$1; m=$2; shift 2; [ -f $R/res/$tag.npz ] && { echo "skip $tag (result exists)"; return; }
  [ -f $ST/flow_$(echo $m | cut -d: -f2)_N$(echo $m | cut -d: -f3).pt ] || { echo "skip $tag (no stats for $m)"; return; }
  waitfree; echo "$(date -u +%H:%M) start $tag ($m)"; $PY rsde_flow.py run $m $tag "$@" --S 32 --bs $BS --mem $MEM > logs/$tag.log 2>&1; rc=$?; echo "$(date -u +%H:%M) end $tag rc=$rc"; }
run fl_r1ms_12 flow:r1_ms:12 $MAIN
run fl_r1ms_24 flow:r1_ms:24 $REFINE
if [ ! -f $ST/flow_r1_ms_N48.pt ] || [ ! -f $ST/flow_e12i_init_N48.pt ]; then
  waitfree; echo "$(date -u +%H:%M) start fit N48"
  FIT_BS=50 $PY -c "import torch, runpy, sys; torch.cuda.set_per_process_memory_fraction($MEM); sys.argv = ['rsde_flow.py', 'fit', 'flow:r1_ms:48', 'flow:e12i_init:48']; runpy.run_path('rsde_flow.py', run_name='__main__')" > logs/flow_fit_b2.log 2>&1; rc=$?
  echo "$(date -u +%H:%M) end fit N48 rc=$rc"
fi
run fl_r1ms_48 flow:r1_ms:48 $REFINE
run fl_init_24 flow:e12i_init:24 $INIT
run fl_init_48 flow:e12i_init:48 $INIT
echo "$(date -u +%H:%M) LANE q16 DONE"
