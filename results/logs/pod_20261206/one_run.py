# One named run of the list of experiments/p27_friend.py, with the same config as its driver builds. Records: NTC_RUNS.
import sys
sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import p27_friend as f
from p17_bench30 import environment
from p20_reserves import v2_config
from ntc.mip_run import run_mip
r = [x for x in f.specs() if x["name"] == sys.argv[1]][0]
cfg = {**v2_config("textures/acg_%s/material.json" % r["asset"].lower(), r["name"], r["seed"]), **(f.FAST if r["fast"] else {}),
       **r["cfg"], "env": environment()}
assert not cfg.get("tf32")
run_mip(cfg)
