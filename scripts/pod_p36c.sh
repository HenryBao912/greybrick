#!/bin/bash
# P36c on a rented NVIDIA GPU (RunPod, the RunPod PyTorch image, SSH only). See experiments/p36c_q8_dev.py.
#
# On the Mac:   git archive --format=tar.gz -o out/p36c_repo.tgz HEAD ntc experiments scripts tests shader \
#                   requirements.txt results/runs_pod.jsonl results/runs_pc.jsonl
#               tar cf out/p36c_textures.tar textures/acg_tiles101 textures/acg_rock035 textures/hutong_wall \
#                   textures/acg_ground054 textures/acg_woodfloor051 textures/acg_fabric061 textures/acg_bark012 \
#                   textures/standin_bricks
#               scp -P PORT -i ~/.ssh/runpod_ed25519 out/p36c_repo.tgz out/p36c_textures.tar root@HOST:/root/
# On the pod:   mkdir -p /root/greybrick && cd /root/greybrick && tar xzf /root/p36c_repo.tgz && tar xf /root/p36c_textures.tar
#               bash scripts/pod_p36c.sh setup    versions, the tests, and small runs of both arms; nothing is recorded
#               bash scripts/pod_p36c.sh run      the 24 runs, the report, and the file to copy back
# Back:         scp /root/p36c_results.tgz and the logs of both steps, check them on the Mac, then TERMINATE the pod.
#               On the Mac: tar xzf p36c_results.tgz in the repo root, then experiments/p36c_q8_dev.py check; report
#
# Two steps, because the 8-bit mode inside a CUDA graph runs for the first time here (the Mac has no CUDA): read the
# end of `setup` before `run`. `run` can be started again: a run with its record is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
step="${1:-}"
PY_FILE=/root/p36c_python

if [ "$step" = "setup" ]; then
    echo "start $(date -u)"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    # The versions of requirements.txt. The image has PyTorch; a venv on top of it takes the other two packages.
    python3 -m venv --system-site-packages /root/venv
    PY=/root/venv/bin/python
    "$PY" -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.15.0') else 1)" 2>/dev/null \
        || "$PY" -m pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
    "$PY" -m pip install -q numpy==2.5.4 pillow==13.0.0
    echo "$PY" > "$PY_FILE"
    "$PY" -c "import torch, numpy, PIL; print('torch', torch.__version__, 'numpy', numpy.__version__, 'pillow', PIL.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
    for t in test_q8 test_fast_v2 test_recipes test_mip_layers; do "$PY" tests/$t.py; done
    echo "=== small runs of both arms (not recorded in the repo)"
    rm -rf out/p36c_smoke_v3c out/p36c_smoke_v3c8 /root/p36c_smoke.jsonl
    NTC_RUNS=/root/p36c_smoke.jsonl "$PY" -u experiments/p36c_q8_dev.py smoke
    rm -rf out/p36c_smoke_v3c out/p36c_smoke_v3c8
    echo "P36C_SETUP_EXIT 0 $(date -u). Read the lines above, then: bash scripts/pod_p36c.sh run"
elif [ "$step" = "run" ]; then
    PY="$(cat "$PY_FILE")"
    echo "=== the 24 runs, start $(date -u)"
    nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw --format=csv,noheader
    export NTC_RUNS=results/runs_pod.jsonl NTC_RUN_PREFIX=p
    "$PY" -u experiments/p36c_q8_dev.py train || echo "P36C: SOME RUNS FAILED, see above"
    echo "=== report (the shader check runs later, on the Mac)"
    "$PY" -u experiments/p36c_q8_dev.py report
    tar czf /root/p36c_results.tgz results/runs_pod.jsonl out/p36c_*
    ls -l /root/p36c_results.tgz
    sha256sum /root/p36c_results.tgz
    echo "P36C_EXIT 0 $(date -u). Copy back: /root/p36c_results.tgz and the logs of both steps. Then terminate the pod."
else
    echo "usage: bash scripts/pod_p36c.sh setup | run"
    exit 1
fi
