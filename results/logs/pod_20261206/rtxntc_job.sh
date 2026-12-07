#!/bin/bash
while tmux has-session -t parity 2>/dev/null || tmux has-session -t repro 2>/dev/null; do sleep 20; done
cd /root/greybrick
mv results/rtxntc_int8_runs.jsonl results/rtxntc_int8_runs_pc_copy.jsonl
mkdir -p /tmp/xdg && chmod 700 /tmp/xdg
export VK_ICD_FILENAMES=/root/nvidia_icd_egl.json XDG_RUNTIME_DIR=/tmp/xdg NTC_CLI=/root/RTXNTC/bin/linux-x64/ntc-cli
echo "start $(date -u)"
.venv/bin/python -u scripts/rtxntc_compare.py --int8 --materials acg_tiles101 acg_ground042
echo "RTXNTC_EXIT $? $(date -u)"
