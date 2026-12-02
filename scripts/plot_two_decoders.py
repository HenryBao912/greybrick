"""The trade between the two decoders that share one set of latents (P11.3, P11.4), 1024, mip 0 only.

One panel per material. Each point is one trained file: x = PSNR of the cheap 16,16 decoder,
y = PSNR of the 64,64 decoder. The label is the weight (how much the latents listen to the cheap decoder).
The dashed lines are the two decoders trained alone, each with its own latents: the corner where they
cross is "no conflict at all", which no shared file can reach.
Writes results/figures/two_decoder_trade.png.
"""
import json

import matplotlib
matplotlib.use("Agg")  # no display needed, we only write a file
import matplotlib.pyplot as plt

OUR_COLOR, NESTED_COLOR, REF_COLOR = "#2a6fdb", "#d9822b", "#6b6b6b"
WEIGHTS = [("_detach", "0"), ("_lw0.1", "0.1"), ("_lw0.3", "0.3"), ("", "1")]
# The decoders trained alone at this recipe: 64,64, and the mean of the 16,16 runs (P11.4).
ALONE = {"hutong": ("hutong wall", ["p10_1_lazy_lr0.06"], ["p10_8_mobile_hutong_plain", "p10_8_mobile_hutong_rowwise"]),
         "standin": ("stand-in bricks", ["p10_2_standin_w0"],
                     ["p10_8_mobile_standin_plain", "p10_8_mobile_standin_rowwise",
                      "p10_8_mobile_standin_plain_seed1", "p10_8_mobile_standin_rowwise_seed1"])}


def main():
    psnr = {}
    for line in open("results/runs.jsonl"):
        r = json.loads(line)
        if r.get("resolution") == 1024 and "psnr_all" in r:
            psnr[r["name"]] = r["psnr_all"]  # the last run of a name wins
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (key, (title, big_names, small_names)) in zip(axes, ALONE.items()):
        big_alone = sum(psnr[n] for n in big_names) / len(big_names)
        small_alone = sum(psnr[n] for n in small_names) / len(small_names)
        ax.axhline(big_alone, color=REF_COLOR, linestyle="--", linewidth=1)
        ax.axvline(small_alone, color=REF_COLOR, linestyle="--", linewidth=1)
        xs = [psnr["p11_two_%s%s_small" % (key, tail)] for tail, _ in WEIGHTS]
        ys = [psnr["p11_two_%s%s" % (key, tail)] for tail, _ in WEIGHTS]
        ax.plot(xs, ys, color=OUR_COLOR, marker="o", linewidth=1.5, label="two separate MLPs")
        for x, y, (_, label) in zip(xs, ys, WEIGHTS):
            ax.annotate("weight " + label, (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8)
        nx = [psnr["p11_nested_%s%s_decode16" % (key, tail)] for tail in ("_lw0.3", "")]
        ny = [psnr["p11_nested_%s%s" % (key, tail)] for tail in ("_lw0.3", "")]
        ax.plot(nx, ny, color=NESTED_COLOR, marker="s", linewidth=1.5, label="nested (shared weights), weights 0.3 and 1")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("cheap decoder 16,16: PSNR, all channels (dB)")
        ax.grid(color="#dddddd", linewidth=0.6)
    axes[0].set_ylabel("big decoder 64,64: PSNR, all channels (dB)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("One file, two decoders, 1024, mip 0 only: what each decoder gets as the weight changes "
                 "(dashed: each decoder trained alone)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("results/figures/two_decoder_trade.png", dpi=150)
    print("wrote results/figures/two_decoder_trade.png")


if __name__ == "__main__":
    main()
