"""Joint codec vs three separate codecs: how many bits to reach the same quality on every map?

Usage: scripts/crossmap_report.py JOINT_RUN_NAME [PREFIX]   (after experiments/p6_crossmap.py; PREFIX p6 or p6s)
For each map, find by linear interpolation the rate at which the single-map codec matches the
joint codec's PSNR on that map. If the three rates add up to more than the joint codec's rate,
compressing the maps together saves bits.
Reported twice: with all bits, and with latent bits only (three codecs carry three MLPs, which
is a fixed cost that matters at 1024 but shrinks at larger sizes).
"""
import json
import math
import sys


def mse(db):
    return 10.0 ** (-db / 10.0)


def quality(run, group):
    """PSNR of one group of maps. 'packed' = roughness and AO together (one MSE over both)."""
    if group == "packed":
        return -10.0 * math.log10((mse(run["psnr_roughness"]) + mse(run["psnr_ao"])) / 2.0)
    return run["psnr_" + group]


def rate_at(points, target):
    """points: sorted (psnr, bits per pixel). Linear interpolation; None if the target is out of range."""
    for (q0, b0), (q1, b1) in zip(points, points[1:]):
        if q0 <= target <= q1:
            return b0 + (b1 - b0) * (target - q0) / (q1 - q0)
    return None


def main(joint_name, prefix="p6"):
    runs = [json.loads(line) for line in open("results/runs.jsonl")]
    joint = [r for r in runs if r["name"] == joint_name][-1]
    px = joint["resolution"] ** 2
    report = {"joint_run": joint["run_id"], "joint_bpp": joint["bpp"], "joint_latent_bpp": joint["latent_bits"] / px, "maps": {}}
    total = total_latent = 0.0
    for group in ("color", "normal", "packed"):
        solo = [r for r in runs if r["name"].startswith("%s_only_%s_" % (prefix, group))
                and r["resolution"] == joint["resolution"] and r["material"] == joint["material"]]
        target = quality(joint, group)
        all_bits = rate_at(sorted((quality(r, group), r["bpp"]) for r in solo), target)
        latent = rate_at(sorted((quality(r, group), r["latent_bits"] / px) for r in solo), target)
        report["maps"][group] = {"joint_psnr": target, "separate_bpp_needed": all_bits, "separate_latent_bpp_needed": latent,
                                 "separate_runs": [r["run_id"] for r in solo]}
        if all_bits is None:
            print("%s: joint quality %.2f dB is outside the range the separate codecs reached" % (group, target))
            total = float("nan")
        else:
            total += all_bits
            total_latent += latent
            print("%-7s joint %.2f dB  ->  separate codec needs %.2f bpp (%.2f bpp of latents)" % (group, target, all_bits, latent))
    report["separate_total_bpp"], report["separate_total_latent_bpp"] = total, total_latent
    print("joint codec: %.2f bpp (%.2f latents).  three separate codecs: %.2f bpp (%.2f latents)" % (
        joint["bpp"], report["joint_latent_bpp"], total, total_latent))
    suffix = "" if prefix == "p6" else "_" + joint["material"]
    json.dump(report, open("results/crossmap_report%s.json" % suffix, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
