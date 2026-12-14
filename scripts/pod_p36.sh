#!/bin/bash
# P36a on a rented NVIDIA GPU (RunPod, the RunPod PyTorch image, SSH only). See experiments/p36_fast_decode.py.
#
# On the Mac:   experiments/p36_fast_decode.py export; build; check; pack
#               scp -P PORT -i ~/.ssh/runpod_ed25519 out/p36_pack.tgz root@HOST:/root/
# On the pod:   mkdir -p /root/greybrick && cd /root/greybrick && tar xzf /root/p36_pack.tgz
#               bash scripts/pod_p36.sh setup     what the GPU has, build, the check of every way; nothing is recorded
#               bash scripts/pod_p36.sh run       the two rounds, the table, and the files to copy back
# Back:         scp the files that `run` names at its end, check them on the Mac, then TERMINATE the pod.
#
# Two steps, because the ways with cooperative vectors run for the first time here (the Mac has none): read the check
# of `setup` before `run`. A way that does not run or fails its check can be repaired or left out (WAYS="half float ...")
# and that is reported. VK_BENCH_CONVERT=cmd makes the driver convert the matrices on the GPU and not on the host.
# The pod needs no PyTorch, no repo clone, no shader compiler and no RTXNTC compression: the pack has the data, the
# references, the SPIR-V from the Mac, the .ntc file that P35 timed and the ntc-cli of the first pod (out/pod_20261206).
set -euo pipefail
cd "$(dirname "$0")/.."
step="${1:-}"
export VK_ICD_FILENAMES=/root/nvidia_icd_egl.json XDG_RUNTIME_DIR=/tmp/xdg
export NTC_CLI=/root/RTXNTC/bin/linux-x64/ntc-cli

if [ "$step" = "setup" ]; then
    echo "start $(date -u)"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    apt-get update -qq >/dev/null
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq g++ libvulkan1 libvulkan-dev >/dev/null
    python3 -c "import numpy" 2>/dev/null || pip install -q numpy
    python3 -c "import PIL" 2>/dev/null || pip install -q pillow || echo "no Pillow: the RTXNTC images are not scored here"
    # Vulkan in the container: NVIDIA's driver through its EGL library (there is no X server), as on the first pod.
    mkdir -p /tmp/xdg && chmod 700 /tmp/xdg
    if [ -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
        sed 's/libGLX_nvidia.so.0/libEGL_nvidia.so.0/' /etc/vulkan/icd.d/nvidia_icd.json > /root/nvidia_icd_egl.json
    else
        cp out/pod_20261206/root/nvidia_icd_egl.json /root/nvidia_icd_egl.json
    fi
    # ntc-cli of the first pod. Its run path is /root/RTXNTC/bin/linux-x64.
    mkdir -p /root/RTXNTC/bin && tar xzf out/pod_20261206/ntc_cli_linux.tgz -C /root/RTXNTC/bin
    "$NTC_CLI" --version
    mkdir -p results/logs
    python3 -u experiments/p36_fast_decode.py build
    echo "=== check (nothing recorded)"
    python3 -u experiments/p36_fast_decode.py check
    echo "P36_SETUP_EXIT 0 $(date -u). Read the check, then: bash scripts/pod_p36.sh run"
elif [ "$step" = "run" ]; then
    echo "=== the two rounds, start $(date -u)"
    nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw --format=csv,noheader
    python3 -u experiments/p36_fast_decode.py run
    echo "=== table"
    python3 -u experiments/p36_fast_decode.py table
    tar czf /root/p36_results.tgz results/vk_decode_runs.jsonl out/p35_rtxntc/p36_*.log
    echo "P36_EXIT 0 $(date -u). Copy back: /root/p36_results.tgz and the logs of both steps. Then terminate the pod."
else
    echo "usage: bash scripts/pod_p36.sh setup | run"
    exit 1
fi
