#!/bin/sh
# Compression time per configuration, through the real command line (train + write files),
# with nothing else on the GPU. Run only when no other training job is running.
# The confirm runs shared the GPU with a second job, so their times are too long.
# Every call logs a row named cli_hutong_wall_<codec>_4bpp; the run ids are in the output.
set -e
M=textures/hutong_wall/material.json
PY=.venv/bin/python
$PY compress.py --material $M --size 1024 --target-bpp 4.0 --weights fp16 --out out/time_quality_1k/
$PY compress.py --material $M --size 1024 --target-bpp 4.0 --weights fp16 --decoder mobile --out out/time_mobile_1k/
$PY compress.py --material $M --size 1024 --target-bpp 4.0 --codec B --out out/time_b_1k/
$PY compress.py --material $M --target-bpp 4.0 --weights fp16 --steps 64000 --out out/time_quality_2k/
$PY compress.py --material $M --target-bpp 4.0 --weights fp16 --decoder mobile --steps 64000 --out out/time_mobile_2k/
