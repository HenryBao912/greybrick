"""The frozen recipes of compress.py --recipe are the configs the clean tests ran. Run: .venv/bin/python tests/test_recipes.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from ntc import presets  # noqa: E402

# The keys a driver adds for one run; a recipe leaves them to the caller.
PER_RUN = ("name", "seed", "material", "size", "save_folder")


def driver_config(extra):
    """What experiments/p31_v3c.py and p29_v3.py pass to run_mip, without the per-run keys and the fast loop."""
    from p20_reserves import v2_config
    cfg = {**v2_config("textures/acg_rock035/material.json", "x", 0), **extra}
    return {k: v for k, v in cfg.items() if k not in PER_RUN}


def test_v2_is_the_recipe_of_the_reserve_test():
    assert presets.recipe("v2") == driver_config({})


def test_v3c_is_the_recipe_of_the_third_clean_test():
    from p31_v3c import ARMS
    assert presets.recipe("v3c") == driver_config(ARMS["v3c"])
    assert presets.recipe("v3c")["layers"][0]["fine_from"] == 2 and "hidden_far" not in presets.recipe("v3c")


def test_the_fast_loop_is_the_one_of_the_clean_tests():
    from p29_v3 import FAST
    assert presets.FAST_LOOP == FAST
    assert presets.recipe("v3c", cuda=True) == {**driver_config(__import__("p31_v3c").ARMS["v3c"]), **FAST}


def test_a_recipe_is_a_copy():
    cfg = presets.recipe("v3c")
    cfg["layers"][0]["fine_from"] = 0
    cfg["steps"] = 1
    assert presets.recipe("v3c")["steps"] == 96000
    assert presets.recipe("v3c")["layers"][0]["fine_from"] == 2, "a caller changed the frozen recipe through a shared list"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
