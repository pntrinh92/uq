#!/usr/bin/env bash
# Move the resumed LFT runs (tmux pnt windows lft_<ladder>_<arm>) onto GPU 2 once it has room (2026-12-10, the
# user's request). Every 120 s: for each run still training elsewhere, if GPU 2 has >= NEED_MB free, kill its window
# (process tree) and relaunch run_lft.sh with GPU_PREFER=2 in window lft2_<ladder>_<arm>; it resumes from
# <tag>_flownet_state.pt (saved atomically, also mid-epoch), so at most a few minutes of training are redone.
# Runs that reached their eval stage or finished are left alone. Log: /data/trinhpn/uq_logs/migrate_lft_gpu2.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NEED_MB=${NEED_MB:-8000}
TARGET=${TARGET:-2}   # 12-10: the user then asked for GPU 6 (free) instead: TARGET=6
LOG=/data/trinhpn/uq_logs/migrate_lft_gpu$TARGET.log
todo=("cifar10 fw" "cifar100 fw" "cifar100 hybrid")
say() { echo "[$(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
tree() { local p=$1; echo "$p"; for c in $(ps -o pid= --ppid "$p"); do tree "$c"; done; }

while [ ${#todo[@]} -gt 0 ]; do
  left=()
  for j in "${todo[@]}"; do
    set -- $j; L=$1; A=$2; out=/data/trinhpn/uq_logs/run_lft_${L}_$A.out
    # only the part of the .out written since the latest training launch (older attempts are appended above it)
    if awk -v t="train_ode_lft_$A attempt" 'index($0,t){buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$out" \
         | grep -qE "LFT_${L}_${A}_(DONE|FAILED)|eval_lft_$A attempt"; then say "$L $A: past training, left as is"; continue; fi
    free=$(nvidia-smi -i $TARGET --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$free" -lt "$NEED_MB" ]; then left+=("$j"); continue; fi
    pane=$(tmux list-windows -t pnt -F '#{window_name} #{pane_pid}' | awk -v w="lft_${L}_$A" '$1==w{print $2}')
    if [ -n "$pane" ]; then
      pids=$(tree "$pane"); tmux kill-window -t "pnt:lft_${L}_$A"; kill $pids 2>/dev/null; sleep 20; kill -9 $pids 2>/dev/null
    fi
    say "$L $A: GPU $TARGET has $free MB free, relaunching there (killed: ${pids:-none})"
    echo "[$(date -u +%H:%M:%S)] migrating to GPU $TARGET" >> "$out"
    tmux new-window -d -t pnt -n "lft${TARGET}_${L}_$A" \
      "cd $HERE && GPU_PREFER=$TARGET bash run_lft.sh $L $A >> $out 2>&1"
    sleep 240   # let it allocate before judging GPU 2's free memory again
  done
  todo=("${left[@]+"${left[@]}"}")
  [ ${#todo[@]} -gt 0 ] && sleep 120
done
say "all LFT runs handled, watcher exits"
