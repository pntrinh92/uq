#!/bin/bash
# waits for a list of result files (or a failed lane) and prints the tables. report_wait.sh early|main|late
source /ephemeral/trinhpn_uq/env.sh; cd /home/ai4life/trinhpn/uq/readout_sde; R=/ephemeral/trinhpn_uq/rsde/res; export CUDA_VISIBLE_DEVICES=""
w() { for i in $(seq 1 $2); do [ -f $R/$1.npz ] && return 0; [ -n "$3" ] && [ ! -d /proc/$3 ] && return 1; sleep 30; done; return 1; }
lane() { ps -eo pid,args | grep "^ *[0-9]* bash jobs/$1" | awk '{print $1}' | head -1; }
case $1 in
early) V=$(lane "q38.sh 6"); w vlm_q2b 400 $V; tail -90 logs/vlm_q2b_run.log | grep -v Warn | cut -c1-120; cat logs/queue_q38.out;;
main) A=$(lane "q28.sh 5 s1"); B=$(lane "q28b.sh 5 s2"); w ar_s2_E_dp 900 $B; w ar_s1_F_dp 900 $A; sleep 20
  $PY compile_eval.py table --n 5000 "cf_teacher=network" "ar_s1_D_dp=s1 D no FM" "ar_s1_E_dp=s1 E FM fixed clock" "ar_s1_F_dp=s1 F block matching" "ar_s2_D_dp=s2 D no FM" "ar_s2_E_dp=s2 E FM fixed clock" "cf_r2=r2 no FM" "cf_r2s1=r2 seed 2 no FM" "cf_r6=r6 FM fixed clock" 2>&1 | grep -v Warn | cut -c1-200
  $PY pairs.py ar_s1_D_dp=s1D ar_s1_E_dp=s1E ar_s1_F_dp=s1F ar_s1_E_dp=s1E ar_s2_D_dp=s2D ar_s2_E_dp=s2E 2>&1 | grep -v Warn; cat logs/queue_q28s1.out logs/queue_q28s2.out;;
late) A=$(lane "q37.sh 5 clipb"); B=$(lane "q37.sh 6 deitb"); w ar_clipb_E_dp 1500 $A; w ar_deitb_E_dp 1500 $B; sleep 200
  for t in clipb deitb; do $PY compile_eval.py table --n 5000 "ar_${t}_network=$t network" "ar_${t}_D_dp=$t no FM" "ar_${t}_E_dp=$t FM" 2>&1 | grep -v Warn | cut -c1-200; $PY pairs.py ar_${t}_D_dp=D ar_${t}_E_dp=E 2>&1 | grep -v Warn; tail -8 logs/substep_$t.log; cat logs/queue_q37$t.out; done;;
esac
