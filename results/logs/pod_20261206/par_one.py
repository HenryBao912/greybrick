# One fast-loop v2 run on Tiles101 (the P23 loop), for the parallel test of the pod. Records: NTC_RUNS.
import sys
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
from p20_reserves import v2_config
from p17_bench30 import environment
from ntc.mip_run import run_mip
seed = int(sys.argv[1])
cfg = {**v2_config("textures/acg_tiles101/material.json", "pod_par3_tiles101_seed%d" % seed, seed),
       "fast": True, "fast_adam": True, "fast_graph": True, "env": environment()}
cfg.pop("save_folder", None)
run_mip(cfg)
