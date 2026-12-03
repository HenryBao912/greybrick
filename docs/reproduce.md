# Reproduce the tables

The quick start (environment, tests, one compression) is in the README. This page has the runs behind the tables. Run every command from the repo root.

The headline runs are `.venv/bin/python experiments/p12_6_chain_decay.py 2 hutong2k` and the same for the other seven keys in that script (run it from the repo root; seeds through the `SEED` variable), and `scripts/headline_report.py` builds the table from the run records. The ASTC side is `experiments/p18_astc_layouts.py` (about 50 minutes of CPU for the eight materials) and `scripts/astc_layouts_report.py`. `scripts/plot_headline.py` draws the figures of the Result section from the tables (`--bench30` for the benchmark).

The benchmark: `scripts/select_materials.py` wrote the selection file (do not run it again, the ambientCG list changes), `scripts/fetch_assets.py bench30` downloads the 30 materials (about 2 GB), `experiments/p17_bench30.py` runs the three methods (about 10 hours on an RTX 4080; the RTXNTC part needs the SDK's `ntc-cli` on an NVIDIA GPU), `experiments/p18_astc_layouts.py` with the 30 folder names makes the other ASTC layouts (about 3 hours of CPU), and `scripts/bench30_report.py` builds the table.

Every run appends one line to a record file: `results/runs.jsonl` (codec A and the first ASTC layout), `results/astc_layout_runs.jsonl` (the five ASTC layouts), `results/rtxntc_runs.jsonl` and `results/rtxntc_int8_runs.jsonl` (RTXNTC; the second file has the FP8 and the INT8 score of each file), `results/unity_runs.jsonl` (Unity). These files hold the runs behind every number here, and the tables name them by id.

For the Unity demo, run `.venv/bin/python scripts/unity_export.py` once (it writes the uncompressed reference chain, which is not in the repo), then open `unity/` in Unity and press Play in `Assets/Scenes/Demo.unity`. The iPhone build, install, start and record transfer are in `scripts/unity_phone.py` (see its docstring); it needs Xcode, Unity's iOS module and a paired phone.

[Back to the README](../README.md)
