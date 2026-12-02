"""P15.4: a picture of the texel cache filling from empty. Presentation only, no new numbers.

Usage: scripts/cache_figure.py [MOVE]        default: walk
Needs the frames saved by the loop (64,64 decoder, budget 32 tiles per frame):
  out/cache_demo_bin out/hutong_wall_Amip2c32_d2_4.57bpp/shader out/cache_demo/MOVE big 1 loop 32 628 0,2,5,12
Top row: the whole 1920x1080 frame (color only). Bottom row: a 480x270 crop near the camera, where level 0 is in view.
Frame 0 shows only the always-present coarse levels; each later frame has 32 more tiles decoded.
Writes results/figures/cache_cold_start.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

W, H = 1920, 1080
FRAMES = [("loop_f000", "frame 0: only the coarse levels"), ("loop_f002", "frame 2: 64 tiles decoded"), ("loop_f005", "frame 5: 160 tiles"),
          ("loop_f012", "frame 12: complete"), ("loop_last", "after the move: every tile present")]
CROP = (slice(700, 970), slice(720, 1200))                # rows, columns: the lower middle of the frame, close to the camera


def main():
    move = sys.argv[1] if len(sys.argv) > 1 else "walk"
    fig, axes = plt.subplots(2, len(FRAMES), figsize=(4.2 * len(FRAMES), 5.2))
    for j, (name, title) in enumerate(FRAMES):
        img = np.fromfile(os.path.join("out/cache_demo", move, "shader_big_%s.u8" % name), np.uint8).reshape(H, W, 8)[..., 0:3]
        axes[0, j].imshow(img)
        axes[0, j].set_title(title, fontsize=10)
        axes[1, j].imshow(img[CROP])
        for ax in axes[:, j]:
            ax.set_xticks([]), ax.set_yticks([])
    axes[0, 0].set_ylabel("1920x1080 frame")
    axes[1, 0].set_ylabel("crop near the camera")
    fig.suptitle("Texel cache from empty, hutong wall (downsampled from an 8K source), 64,64 decoder, 32 tiles per frame, %s move" % move, fontsize=11)
    fig.tight_layout()
    fig.savefig("results/figures/cache_cold_start.png", dpi=110)
    print("wrote results/figures/cache_cold_start.png")


if __name__ == "__main__":
    main()
