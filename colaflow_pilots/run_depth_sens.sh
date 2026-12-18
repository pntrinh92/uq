#!/bin/bash
# Depth-sensitivity spectrum runs (12-11). Each run waits for GPU budget; outputs /data/trinhpn/uq_ckpt/imagenet/depth_sens.
set -o pipefail
cd /home/ai4life/trinhpn/uq/colaflow_pilots
source /ephemeral/trinhpn_uq/env.sh
export LADDER=imagenet
E12I=/ephemeral/trinhpn_uq/ckpt/ode_exp12i_flownet.pt
INIT=/data/trinhpn/uq_ckpt/imagenet/e12i_init_flownet.pt
FOLD=/data/trinhpn/uq_ckpt/imagenet/folded/e12i.pt
LOG=/data/trinhpn/uq_logs/imagenet/depth_sens.log
while read -r name kind n spec nid ood; do
  [ -z "$name" ] && continue
  [ -f "/data/trinhpn/uq_ckpt/imagenet/depth_sens/ds_$name.npz" ] && { echo "skip $name"; continue; }
  bash ../budget_wait.sh 10000 && $PY depth_sensitivity.py run "$name" "$kind" "$n" "$spec" "$nid" $ood 2>&1 | grep -v -i warn | tee -a "$LOG" || echo "DS_FAILED $name" | tee -a "$LOG"
done <<LIST
teacher_b12 vit_block 12 teacher 1500 ood
e12i_f12 field 12 $E12I 1500 ood
init_f24 field 24 $INIT 600
e12i_f24 field 24 $E12I 600
init_f48 field 48 $INIT 600
e12i_f48 field 48 $E12I 600
teacher_sub24 vit_sub 24 teacher 600
e12i_sub24 vit_sub 24 $FOLD 600
LIST
echo DS_ALL_DONE | tee -a "$LOG"
