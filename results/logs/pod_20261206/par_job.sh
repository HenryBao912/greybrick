#!/bin/bash
# Last: one fast-loop run alone, then three at the same time. GPU use sampled every second. One record file per process.
while tmux has-session -t parity 2>/dev/null || tmux has-session -t repro 2>/dev/null || tmux has-session -t rtxntc 2>/dev/null; do sleep 20; done
cd /root/greybrick
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw --format=csv,noheader -l 1 > /root/par_gpu.csv &
SMI=$!
echo "alone_start $(date -u +%s)"
NTC_RUNS=results/runs_pod_par3.jsonl NTC_RUN_PREFIX=q3 .venv/bin/python -u /root/par_one.py 3 > /root/par_alone.log 2>&1
echo "alone_end $(date -u +%s)"
echo "three_start $(date -u +%s)"
P=""
for s in 0 1 2; do NTC_RUNS=results/runs_pod_par$s.jsonl NTC_RUN_PREFIX=q$s .venv/bin/python -u /root/par_one.py $s > /root/par_$s.log 2>&1 & P="$P $!"; done
wait $P
echo "three_end $(date -u +%s)"
kill $SMI
