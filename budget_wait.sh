#!/bin/bash
# usage: bash budget_wait.sh <MiB needed>
# Lab registration (2026-12-12, the user): our jobs may use GPU 2 only, at most 35 GiB (35840 MiB) in total.
# Blocks until our current GPU memory plus <MiB needed> fits under LIMIT_MIB (default 35840). "Ours" = processes of
# our envs / scripts. A lock serializes the waiters, and the winner keeps it for RAMP_SEC (default 300 s) after
# returning, so that the next waiter sees the new job's memory once it has ramped up.
NEED=${1:?usage: budget_wait.sh <MiB needed>}; LIMIT=${LIMIT_MIB:-35840}; RAMP=${RAMP_SEC:-300}
ours() {
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | while IFS=', ' read -r p m; do
    a=$(ps -o args= -p "$p" 2>/dev/null)
    case "$a" in *trinhpn_uq/envs/*|*compile_director*|*compile_flow*|*straight_eval*|*compile_imdb*|*compile_cola*|*expert_laplace*|*resolution_eval*|*depth_consist*|*hidden_noise_check*|*denoise_compile*|*laplace_mc*|*fold_check*|*bench_eval*|*liouville*|*depth_sensitivity*|*viz_learning*|*deit_check*) echo "$m";; esac
  done | awk '{s += $1} END {print s + 0}'
}
exec 9>/ephemeral/trinhpn_uq/budget.lock
flock 9
while :; do
  t=$(ours)
  [ $((t + NEED)) -le "$LIMIT" ] && break
  echo "budget_wait: ours $t MiB + $NEED MiB > $LIMIT MiB ($(date -u +%H:%M)); waiting"
  sleep 120
done
echo "budget_wait: ours $t MiB + $NEED MiB fits under $LIMIT MiB ($(date -u +%H:%M))"
sleep "$RAMP" &   # inherits fd 9: holds the lock while the caller's job ramps up
