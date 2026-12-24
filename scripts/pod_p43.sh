#!/bin/bash
# P43 for RTXNTC, on a rented NVIDIA GPU (RunPod, the RunPod PyTorch image, SSH only). See experiments/p43_mips.py and
# scripts/rtxntc_mips.py. NOT RUN YET: a pod needs Henry's approval.
#
# On the Mac, after the commit that holds these files:
#     git archive --format=tar.gz -o out/p43_pack.tgz HEAD ntc scripts textures/hutong_wall textures/standin_bricks \
#         textures/acg_tiles101/material.json textures/acg_ground054/material.json textures/acg_woodfloor051/material.json \
#         textures/acg_fabric061/material.json textures/acg_rock035/material.json textures/acg_bark012/material.json
#     scp -P PORT -i ~/.ssh/runpod_ed25519 out/p43_pack.tgz out/pod_20261206/ntc_cli_linux.tgz root@HOST:/root/
#     The hutong wall is our own asset and is NOT on the internet: it goes up in the pack (it is tracked in git, as the
#     stand-in bricks are). The other six come from ambientcg.com on the pod.
# On the pod:
#     mkdir -p /root/greybrick && cd /root/greybrick && tar xzf /root/p43_pack.tgz
#     bash scripts/pod_p43.sh 2>&1 | tee /root/p43.log
# Back: scp /root/p43_results.tgz and /root/p43.log. On the Mac: tar xzf p43_results.tgz in the repo root (no file of
# the repo is overwritten: the names start with p43_ or are new), then  scripts/rtxntc_mips.py report
# Then TERMINATE the pod.
#
# What it does: the eight materials at 3.75 and 5.0 bits per pixel (chain bpp 4.03 and 5.37, on both sides of the 4.67
# of v3c), seed 1, 100,000 steps, scripts/rtxntc_compare.py --int8 --keep-images: 16 .ntc files, each decoded with the FP8
# and the INT8 weights. Then scripts/rtxntc_mips.py on each of the 32 folders. A second start goes on where the first stopped.
#
# Time, an estimate and not a measurement of this script: in results/rtxntc_int8_runs.jsonl (RTX 4080, i0001 to i0048,
# 3 Dec) the 16 compressions of these rates took 272 s and their decodes 32 s, and all 48 files of that run took 18
# minutes from the first record to the last, so about 6 minutes for 16 files. With the setup, the downloads (about 420 MB)
# and the scoring of 32 folders: 15 to 25 minutes of pod time.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "start $(date -u)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# The log of rtxntc_compare.py must start empty: with the records of the Mac in it, every run would be skipped.
if [ -f results/rtxntc_int8_runs.jsonl ] && [ ! -f out/p43_started ]; then
    echo "results/rtxntc_int8_runs.jsonl is there before the first start: wrong pack"
    exit 1
fi
mkdir -p out results/logs && touch out/p43_started

apt-get update -qq >/dev/null
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libvulkan1 >/dev/null
python3 -c "import numpy" 2>/dev/null || pip install -q numpy
python3 -c "import PIL" 2>/dev/null || pip install -q pillow

# Vulkan in the container: NVIDIA's driver through its EGL library (there is no X server), as on the first pod.
mkdir -p /tmp/xdg && chmod 700 /tmp/xdg
if [ -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
    sed 's/libGLX_nvidia.so.0/libEGL_nvidia.so.0/' /etc/vulkan/icd.d/nvidia_icd.json > /root/nvidia_icd_egl.json
else
    icd='{"library_path": "libEGL_nvidia.so.0", "api_version": "1.4.329"}'
    echo "{\"file_format_version\": \"1.0.1\", \"ICD\": $icd}" > /root/nvidia_icd_egl.json
fi
export VK_ICD_FILENAMES=/root/nvidia_icd_egl.json XDG_RUNTIME_DIR=/tmp/xdg

# The ntc-cli that was built on the first pod. Its run path is /root/RTXNTC/bin/linux-x64.
mkdir -p /root/RTXNTC/bin && tar xzf /root/ntc_cli_linux.tgz -C /root/RTXNTC/bin
export NTC_CLI=/root/RTXNTC/bin/linux-x64/ntc-cli
"$NTC_CLI" --version

python3 scripts/fetch_assets.py materials
python3 scripts/rtxntc_compare.py --selftest

echo "=== compress and decode"
python3 -u scripts/rtxntc_compare.py --tool "$NTC_CLI" --bpp 3.75 5.0 --seeds 1 --int8 \
    --keep-images --keep-files --work out/p43_rtxntc

echo "=== made mips"
RUNS=results/rtxntc_int8_runs.jsonl
# one line for each record: name, material
python3 -c "import json; [print(r['name'], r['material']) for r in map(json.loads, open('$RUNS'))]" > out/p43_names.txt
while read -r name material; do
    python3 -u scripts/rtxntc_mips.py score --folder "out/p43_rtxntc/$material/${name}_vk" --material "$material" --weights FP8 \
        --name "$name" --runs "$RUNS"
    python3 -u scripts/rtxntc_mips.py score --folder "out/p43_rtxntc/$material/${name}_vk_int8" --material "$material" \
        --weights INT8 --name "$name" --runs "$RUNS"
done < out/p43_names.txt
python3 scripts/rtxntc_mips.py report

# Only records, logs and the .ntc files go back. The log of rtxntc_compare.py gets a p43_ name: the Mac has a file with its name.
rm -rf results/logs/p43_pod && mkdir -p results/logs/p43_pod
cp results/logs/rtxntc_*_int8.log results/logs/p43_pod/
cp "$RUNS" results/p43_rtxntc_int8_runs.jsonl
tar czf /root/p43_results.tgz results/rtxntc_made_mips_runs.jsonl results/p43_rtxntc_int8_runs.jsonl results/logs/p43_pod \
    out/p43_rtxntc/*/*.ntc
ls -l /root/p43_results.tgz
sha256sum /root/p43_results.tgz
files="$(wc -l < out/p43_names.txt)"
if [ "$files" -ne 16 ]; then
    echo "P43_EXIT 1 $(date -u): $files of 16 files have a record: see the FAILED lines. Start again, or copy back what is there."
    exit 1
fi
echo "P43_EXIT 0 $(date -u). Copy back: /root/p43_results.tgz and /root/p43.log. Then TERMINATE the pod."
