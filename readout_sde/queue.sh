#!/bin/bash
# queue.sh GPU MEM BS WAIT_PID JOBFILE : run the lines of JOBFILE ("model tag cfg ... [--opts]") one after another on GPU,
# after process WAIT_PID (0 = none) has exited. Logs in logs/<tag>.log.
GPU=$1; MEM=$2; BS=$3; WAIT=$4; JOBS=$5; PY=/data/nvidia/conda_envs/dailam/bin/python
cd /home/ai4life/trinhpn/uq/readout_sde
if [ "$WAIT" != "0" ]; then while kill -0 $WAIT 2>/dev/null; do sleep 60; done; fi
while read -r model tag rest; do
  [ -z "$model" ] && continue
  CUDA_VISIBLE_DEVICES=$GPU $PY rsde2.py run $model $tag $rest --bs $BS --mem $MEM > logs/$tag.log 2>&1
done < $JOBS
