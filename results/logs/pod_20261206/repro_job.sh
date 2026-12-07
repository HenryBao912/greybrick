#!/bin/bash
# The last four reproduce runs at the same time, each with its own record file (no two writers on one file).
cd /root/greybrick
echo "repro_start $(date -u +%s)"
i=0
for n in p27_ground042_v2 p27_bricks043_v2 p27_corrugatedsteel008c_v2 p27_ground079s_v2; do
  i=$((i+1))
  NTC_RUNS=results/runs_pod_r$i.jsonl NTC_RUN_PREFIX=p$i .venv/bin/python -u /root/one_run.py $n > /root/repro_$i.log 2>&1 &
done
# the driver would start run 4 after run 3: stop it as soon as run 3 has its record
( while [ "$(wc -l < results/runs_pod.jsonl)" -lt 3 ]; do sleep 2; done; tmux kill-session -t parity; echo "driver stopped after run 3 $(date -u)" ) &
wait
echo "repro_end $(date -u +%s)"
