#!/bin/bash
# Waits until the two IMDB runs on GPU 1 (ours_d1 s2, ours_d2 s0) have finished, then starts the remaining seeds there.
L=/data/trinhpn/uq_nlp/imdb/logs
until grep -q "_DONE\|_FAILED" $L/ours_d1_s2.log && grep -q "_DONE\|_FAILED" $L/ours_d2_s0.log; do sleep 60; done
cd /home/ai4life/trinhpn/uq/nlp_compile
for s in 1 3 4; do tmux new-window -d -t pnt -n imdb_d1_s${s}b "GPU=1 bash run_imdb2.sh $s"; sleep 5; done
tmux new-window -d -t pnt -n imdb_dopt_s0b "GPU=1 FLOW_OPT=director FLOW_TAG=ours_d1_diropt bash run_imdb2.sh 0"
echo QUEUE_GPU1_LAUNCHED
