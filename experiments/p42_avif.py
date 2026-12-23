"""P42: AVIF as a rival for the size of the download. The v3c file against AVIF of level 0, at the same PSNR of the maps.

Why: the README says that a v3c file is a smaller download than plain ASTC and than Basis Universal. Both rivals are
block formats that the GPU can sample. For the size of a DOWNLOAD alone there is a stronger kind of rival: an image
codec. AVIF is the still picture format of AV1, each phone of today can decode it, and the device can unpack it one
time and make the mip levels itself. Nothing in this repo has measured it. A note of 15 Dec 2026 (Codex, an
exploratory check with no rule) says that AVIF of level 0 alone needs 18.49 MiB for the eight development materials
where v3sc needs 18.64 MiB. Henry asked for this test on 23 Dec 2026 and gave the ratio, the lines and the setup.
CPU only, on the Mac. No time is a result.

WHAT IS COMPARED. The eight development materials, 2048x2048, seed 0.
  v3c     the files out/p36c_<key>_v3c (records p0012 to p0026). Download = the bytes of its record: 2,449,472 for each
          material (the grids of all 12 mip levels and both decoders, as P37 and P39; the text header of 1.1 kB is not in
          it, 0.05%).
  AVIF    level 0 ONLY. The mip levels are not stored, because the device can make them after it unpacks level 0. So the
          v3c file pays for 12 levels and AVIF pays for one. This choice favors AVIF, and the report says so.
          Download = the sum of the sizes of the .avif files of the material, containers included.
  Quality = the PSNR over the eight channels of level 0 (ntc.metrics.psnr, 8-bit values against the uncompressed maps),
  as every table of the repo.

THE RULE, written on 24 Dec 2026 before any AVIF encode of this experiment.
  Target of a material = the level-0 PSNR of the direct decode of its v3c file (PyTorch, 8 bits).
  The rival = the AVIF mix with the smallest download whose level-0 PSNR is the same or better. Exact: no tolerance. A
    mix is one setting (quality, bit depth) for each stream of the material, each stream with its own.
  ratio = the download of the rival / the download of the v3c file. Above 1: the v3c file is smaller.
  Primary outcome: the median of the ratio over the eight materials (the mean of the 4th and the 5th value), and the
  count of materials with a ratio above 1.
    HOLDS   the median is 1.2 or more, AND the ratio is above 1 on 6 of 8 or more.
    LOST    the median is 1.0 or less.
    TIE     all other cases (also a median of 1.2 or more with fewer than 6 above 1).
  The words are about one claim: "a v3c file is a smaller download than the maps in the best common format, at the same
  PSNR". HOLDS: the claim holds against AVIF too, on these eight. LOST: it does not, and the README must say so next to
  the Basis figure. TIE: no claim against AVIF in either direction.
  The run is one time. No setting is added after the first ratio is known. If a fault is found after that, the fault,
  the old result and the new result are all reported.

THE SETUP OF AVIF. It must be strong: the best that a careful developer gets, not a default.
  Tool: avifenc and avifdec 1.4.2 (the official release, libaom 3.14.1, dav1d 1.5.3), the all-intra mode for stills.
  Streams: color as three planes, 4:4:4. Normal X, normal Y, roughness and AO as one gray image each (4:0:0). Z is
    rebuilt from the decoded X and Y (rebuild_z of P18, as every table of the repo). So each map has its own quality.
  Bit depth: 8 and 10 for every stream; the search picks. The source is 8 bits; 10 bits is the depth inside the codec.
  The conversion to the planes and back is done here in floating point and rounded one time, so that no fast path of a
    library adds an error. The files are standard AVIF files with the right color tags.
  Fixed: one tile, tune for PSNR if the pilot agrees (avifenc tunes a still color image for the eye by default, which
    costs PSNR), one thread for each encode.
  Quality grid: fine. avifenc maps its quality 0..100 to 64 steps of the quantizer. The search gets every one of the
    steps that can be in a best mix: a coarse grid over the whole range first, then every step near the chosen one,
    again and again until the chosen step of each stream has all its neighbors at a distance of 3 or less on both
    sides, at both bit depths.
  THE PILOT fixes the rest: the encoder speed, the color matrix, the tuning, and if one three-plane normal image is
    better than separate X and Y. It runs on three materials that are NOT in the eight, named here before any encode:
    Ground092B (rough), WoodFloor066A (smooth), Carpet011 (a fabric). It scores AVIF against AVIF only: bytes at the same
    PSNR (mean difference of the log of the bytes over the shared range of PSNR). It computes no ratio to a v3c file.
    Speed: the slowest one for which the whole run is estimated at 8 hours or less on this Mac. The other choices: the
    setting with the fewest bytes at the same PSNR; if two are within 0.5% or if the winner depends on the material,
    both go into the search. The result of the pilot is written below in its own commit before the first encode of one
    of the eight materials with these settings.

THE CHECKS, in this order. If one fails, the run stops until the cause is known.
  1  The note is made again with its own setup (Pillow 13.0.0, speed 8, quality 15 25 35 45 55 65 75 85 90 95 100, 8
     bits, the level-0 PSNR of the v3sc records c0524, c0527, c0530 to c0535 as the target): 18.49 MiB for AVIF, 18.64
     MiB for v3sc, and the five quality values of each material. If it does not match, the cause is found and reported.
  2  The level 0 of each v3c decode is within 0.01 dB of its record (as P37 and P39).
  3  The search agrees with a brute-force answer on random made-up data (tests/test_p42_search.py).
  4  The path adds no error of its own: at the lossless setting a gray stream comes back with every value equal.
  5  The chosen mix of each material is decoded again from its files: the PSNR of the eight channels with ntc.metrics is
     the PSNR of the search (within 0.0001 dB), and the file sizes add up to the download of the search. Pillow, an
     independent reader, opens each chosen file and is within 1 step of our decode on every value of a gray stream.
  6  The FLIP score of each v3c decode with the picture of P39 is the score that P39 recorded (within 0.000001).

ALSO REPORTED, whatever they show. None of these changes the word.
  - Each material alone. The mean of the ratio, and the ratio of the summed bytes.
  - v3sc (records c0524, c0527, c0530 to c0535 of P31, seed 0, 2,442,992 bytes for each): the same ratio at the level-0
    PSNR of its record. Six of its eight files are not on this Mac, so it has no FLIP score.
  - The FLIP score of the chosen AVIF mix with the picture of P39 (experiments/p39_flip.py: five lit cases, the
    exposure of the uncompressed maps), next to the score of the v3c file and of the Basis rival of P39. The mix is
    chosen by PSNR. A search by FLIP can give another mix, and it is not done here.
  - The ratio if v3c also stores level 0 only: the first grid of each layer and the near decoder, 2,113,840 bytes. It
    is a sum of the sizes of the parts, not a file that exists, and it needs a check that level 0 reads nothing else.
  - The setting that was chosen for each stream, and how much the strong setup gains over the setup of the note.

WHAT AVIF CANNOT DO, and what this test does not say. A GPU cannot sample an AVIF file. The device must unpack it: to
plain 8-bit textures (at 8 channels about 14 times the size of the v3c file for level 0 alone), or with one more lossy
encode to ASTC. A v3c file can stay as it is in GPU memory and be decoded for each texel. So this test is about the
download only. It says nothing about GPU memory, load time or decode cost, and no result here is a memory result.
Other limits: development materials and one seed, which favor codec A, so HOLDS here would only be a reason for a
held-out test. PSNR is not a perceptual measure. JPEG XL, WebP and a general compressor on top of a v3c file are not
tested.

WHAT I EXPECT (guesses, written before the run, by Claude Opus 5.6). I know the numbers of the note: AVIF at a fast
speed with default tuning is 0.99 times v3sc in the sum, and smaller on four of eight. v3c has 0.1 to 0.9 dB more than
v3sc for the same size, which costs AVIF a few percent more. A slow encoder tuned for PSNR, with 10 bits and a fine
grid, should give AVIF 10% to 25% fewer bytes than the setup of the note.
  - The word: LOST. The median ratio is 0.75 to 0.95. Above 1 on 2 or 3 of 8.
  - Ratio of the summed bytes: 0.80 to 0.95. Against v3sc the median is 0.01 to 0.05 lower than against v3c.
  - The lowest ratio is on Tiles101 or WoodFloor051 (smooth). The highest is on Ground054, Rock035 or Fabric061.
  - 10 bits is chosen for color on 8 of 8, and for most gray streams.
  - With level 0 alone in the v3c file the median ratio is 0.87 to 1.10.
  - FLIP: the chosen AVIF mix has a lower (better) score than the v3c file on 5 or more of 8.

Usage: written with the scripts, in the commit after this one.
"""
