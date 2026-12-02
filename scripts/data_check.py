"""Phase 0 data check. Run: .venv/bin/python scripts/data_check.py

Checks the inputs before any training, because wrong inputs waste every later run.
Writes results/data_check.json and docs/figures/hutong_contact_sheet.png.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.data import SLICES, load_material  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
HUTONG = "textures/hutong_wall"
STANDIN = "textures/standin_bricks"


def load_gray_float(path, size):
    """Any image (8 or 16 bit) as float64 (size, size), first channel only, scaled to [0, 1]."""
    im = Image.open(path)
    scale = 65535.0 if im.mode.startswith("I") else 255.0
    if im.mode not in ("L", "I;16", "I"):
        im = im.getchannel(0)
    im = im.convert("F")  # float so Lanczos works on 16-bit data
    if im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.float64) / scale


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def basic_stats(mat):
    out = {"shape": list(mat.shape), "dtype": str(mat.dtype)}
    for name, sl in SLICES.items():
        m = mat[..., sl]
        out[name] = {"min": int(m.min()), "max": int(m.max()), "mean_0_1": float(m.mean() / 255.0)}
    n = mat[..., SLICES["normal"]].astype(np.float64) / 255.0 * 2.0 - 1.0
    length = np.linalg.norm(n, axis=-1)
    out["normal_length"] = {"mean": float(length.mean()), "min": float(length.min()), "max": float(length.max())}
    out["normal_z_positive_fraction"] = float((n[..., 2] > 0).mean())
    out["normal_z_mean"] = float(n[..., 2].mean())
    return out


def normal_convention(normal_path, height, size):
    """Correlate the normal's green (and red) with the height gradient.

    The sign for a known OpenGL map (the stand-in NormalGL) is the reference;
    we do not trust a formula for which sign is which.
    """
    n = np.asarray(Image.open(normal_path).convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float64)
    n = n / 255.0 * 2.0 - 1.0
    d_row = np.gradient(height, axis=0)  # height change going DOWN the image
    d_col = np.gradient(height, axis=1)  # height change going RIGHT
    return {"corr_green_vs_dheight_down": corr(n[..., 1], d_row), "corr_red_vs_dheight_right": corr(n[..., 0], d_col)}


def ao_roughness_evidence(ao, rough, height):
    """AO should be darker where the surface is low (mortar lines)."""
    low = height < np.quantile(height, 0.10)
    high = height > np.quantile(height, 0.50)
    return {
        "corr_ao_vs_height": corr(ao, height), "corr_roughness_vs_height": corr(rough, height),
        "ao_mean_lowest10pct_height": float(ao[low].mean()), "ao_mean_upper_half_height": float(ao[high].mean()),
        "roughness_mean_lowest10pct_height": float(rough[low].mean()),
        "roughness_mean_upper_half_height": float(rough[high].mean()),
        "ao_mean": float(ao.mean()), "roughness_mean": float(rough.mean()),
    }


def contact_sheet(mats, path, thumb=512):
    """One row per material: color, normal, roughness, AO."""
    rows = []
    for mat in mats:
        tiles = []
        for name, sl in SLICES.items():
            m = mat[..., sl]
            m = np.repeat(m, 3, axis=-1) if m.shape[-1] == 1 else m
            tiles.append(np.asarray(Image.fromarray(m).resize((thumb, thumb), Image.LANCZOS)))
        rows.append(np.concatenate(tiles, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def main():
    size = 2048
    report = {}
    hutong, _ = load_material(HUTONG + "/material.json")
    standin, _ = load_material(STANDIN + "/material.json")
    report["hutong_wall"] = basic_stats(hutong)
    report["standin_bricks"] = basic_stats(standin)

    h_hut = load_gray_float(HUTONG + "/source_8k/T_BrickWall08_H.PNG", size)
    h_std = load_gray_float(STANDIN + "/Bricks059_2K-PNG_Displacement.png", size)
    report["normal_convention"] = {
        "standin_NormalGL": normal_convention(STANDIN + "/Bricks059_2K-PNG_NormalGL.png", h_std, size),
        "standin_NormalDX": normal_convention(STANDIN + "/Bricks059_2K-PNG_NormalDX.png", h_std, size),
        "hutong_file_named_gl": normal_convention(HUTONG + "/hutong_wall_normal_gl_2k.png", h_hut, size),
        "hutong_file_named_dx": normal_convention(HUTONG + "/hutong_wall_normal_dx_2k.png", h_hut, size),
        "hutong_raw_unreal_export": normal_convention(HUTONG + "/source_8k/T_BrickWall08_N.PNG", h_hut, size),
    }
    with open(HUTONG + "/material.json") as fp:
        report["normal_convention"]["manifest_now_points_at"] = json.load(fp)["maps"]["normal"]["file"]

    f = lambda m, c: m[..., c].astype(np.float64) / 255.0  # noqa: E731
    report["ao_roughness"] = {
        "standin (known labels)": ao_roughness_evidence(f(standin, 7), f(standin, 6), h_std),
        "hutong as in manifest (AO=R, roughness=G)": ao_roughness_evidence(f(hutong, 7), f(hutong, 6), h_hut),
    }

    # Confirm which source channel each 2K file came from, and that blue really is empty.
    arm = Image.open(HUTONG + "/source_8k/T_BrickWall08_ARM.PNG")
    chans = {c: np.asarray(arm.getchannel(c).resize((size, size), Image.LANCZOS), dtype=np.float64) / 255.0 for c in "RGB"}
    report["arm_source"] = {
        "mode": arm.mode, "blue_max_2k": float(chans["B"].max()), "blue_mean_2k": float(chans["B"].mean()),
        "corr_ao_file_vs_R": corr(f(hutong, 7), chans["R"]), "corr_ao_file_vs_G": corr(f(hutong, 7), chans["G"]),
        "corr_roughness_file_vs_G": corr(f(hutong, 6), chans["G"]), "corr_roughness_file_vs_R": corr(f(hutong, 6), chans["R"]),
    }

    os.makedirs("docs/figures", exist_ok=True)
    contact_sheet([hutong, standin], "docs/figures/hutong_contact_sheet.png")
    with open("results/data_check.json", "w") as fp:
        json.dump(report, fp, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
