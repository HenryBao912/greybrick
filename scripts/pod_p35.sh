#!/bin/bash
# P35 on a rented NVIDIA GPU (RunPod, the RunPod PyTorch image, SSH only). See experiments/p35_vulkan_decode.py.
#
# On the Mac:   experiments/p35_vulkan_decode.py export; build; check; pack
#               scp -P PORT -i ~/.ssh/runpod_ed25519 out/p35_pack.tgz root@HOST:/root/
# On the pod:   mkdir -p /root/greybrick && cd /root/greybrick && tar xzf /root/p35_pack.tgz && bash scripts/pod_p35.sh
# Back:         scp the files this script names at its end, check them on the Mac, then TERMINATE the pod.
#
# The pod needs no PyTorch, no repo clone and no shader compiler: the pack has the data folders, the PyTorch decode
# for the check, the SPIR-V that passed the check on the Mac, the RTXNTC inputs and the ntc-cli that was built on the
# first pod (out/pod_20261206). About 10 minutes of pod time.
set -euo pipefail
cd "$(dirname "$0")/.."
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
export VK_ICD_FILENAMES=/root/nvidia_icd_egl.json XDG_RUNTIME_DIR=/tmp/xdg

# ntc-cli of the first pod. Its run path is /root/RTXNTC/bin/linux-x64.
mkdir -p /root/RTXNTC/bin && tar xzf out/pod_20261206/ntc_cli_linux.tgz -C /root/RTXNTC/bin
export NTC_CLI=/root/RTXNTC/bin/linux-x64/ntc-cli
"$NTC_CLI" --version

mkdir -p results/logs
python3 -u experiments/p35_vulkan_decode.py build
echo "=== check (nothing recorded)"
python3 -u experiments/p35_vulkan_decode.py check
echo "=== RTXNTC files"
python3 -u experiments/p35_vulkan_decode.py rtxntc
echo "=== the two rounds"
nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw --format=csv,noheader
python3 -u experiments/p35_vulkan_decode.py run
echo "=== table"
python3 -u experiments/p35_vulkan_decode.py table
tar czf /root/p35_results.tgz results/vk_decode_runs.jsonl out/p35_rtxntc/*.log out/p35_rtxntc/*.ntc
echo "P35_EXIT 0 $(date -u). Copy back: /root/p35_results.tgz and the log of this script. Then terminate the pod."
