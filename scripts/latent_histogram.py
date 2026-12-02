"""How evenly are the latent codes used? Histogram and entropy of the headline files.

Reads the eight seed-0 headline chain files (r1049 to r1056, folders out/p12_6_chain_<material>_d2)
straight from latents.bin and counts how often each code occurs:
  grid 0      2-bit codes (4 values), the first grid
  grids 1-5   4-bit codes (16 values), the smaller grids
For each part it reports the share of each code and the zeroth-order entropy
H = -sum p log2 p in bits per code. H x count is the smallest size a memoryless entropy coder
(Huffman or arithmetic coding of each code on its own) could reach for that part;
a coder with context could go lower. The file itself stays fixed-rate (random access),
so this is what entropy coding would save on the download, not in GPU memory.

Output: results/latent_histogram.json. Nothing is trained; nothing in the codec changes.
    python scripts/latent_histogram.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ntc.container import unpack_bits  # noqa: E402
from ntc.mips import MipCodec  # noqa: E402

RUNS = [("r1049", "hutong2k"), ("r1050", "standin2k"), ("r1051", "tiles101"), ("r1052", "ground054"),
        ("r1053", "woodfloor051"), ("r1054", "fabric061"), ("r1055", "rock035"), ("r1056", "bark012")]


def entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def part(codes, levels):
    counts = np.bincount(codes.astype(np.int64), minlength=levels)
    return {"values": int(codes.size), "share": [round(float(c) / codes.size, 4) for c in counts],
            "entropy_bits": round(entropy(counts), 4), "stored_bits_per_value": int(math.log2(levels))}


def main():
    rows = []
    for run, name in RUNS:
        folder = os.path.join("out", "p12_6_chain_%s_d2" % name)
        header = json.load(open(os.path.join(folder, "header.json")))
        model = MipCodec(header["cfg"], header["size"])          # only for the grid sizes and bit depths
        first = int(model.gsize[0]) ** 2
        rest = model.table.shape[0] - first
        data = open(os.path.join(folder, "latents.bin"), "rb").read()
        split = (first * model.ch * model.bits + 7) // 8
        a = unpack_bits(data[:split], model.bits, first * model.ch)
        b = unpack_bits(data[split:], model.low_bits, rest * model.ch)
        g0 = part(a, 2 ** model.bits)
        gs = part(b, 2 ** model.low_bits)
        stored = a.size * model.bits + b.size * model.low_bits
        ideal = a.size * g0["entropy_bits"] + b.size * gs["entropy_bits"]
        rows.append({"run": run, "folder": folder, "grid0": g0, "small_grids": gs,
                     "latent_bits_stored": int(stored), "latent_bits_at_entropy": round(ideal),
                     "saving_share": round(1 - ideal / stored, 4)})
        print("%s %-13s grid0 share %s H=%.3f of %d | small H=%.3f of %d | latents %.1f%% smaller at entropy"
              % (run, name, g0["share"], g0["entropy_bits"], model.bits, gs["entropy_bits"], model.low_bits,
                 100 * (1 - ideal / stored)))
    json.dump({"what": __doc__.strip().splitlines()[0], "rows": rows},
              open("results/latent_histogram.json", "w"), indent=1)


if __name__ == "__main__":
    main()
