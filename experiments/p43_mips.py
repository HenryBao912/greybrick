"""P43: mip levels made from the decoded level 0 of a v3c file, against the levels that the file decodes by itself.

Why: a v3c file has grids for all 12 mip levels and a second decoder for levels 2 and smaller. P42 (AVIF) stored level 0
only, because a device can make the small levels from it. A note of 15 Dec 2026 (Codex, an exploratory check with no rule)
says that this is also better for v3c: levels made from the decoded level 0 are nearer to the reference than the levels
of the file. If that is true, the small-level grids and the second decoder cost bytes and give nothing back, for every
use that decodes the whole of level 0. Henry asked for this test on 25 Dec 2026 and gave the lines. CPU only, on the
Mac. No new training. No time measured here is a result.

WHAT IS COMPARED. The eight files out/p36c_<key>_v3c, seed 0 (records p0012, p0014, ... p0026), 2048x2048. For each level k from
1 to 5:
  own     level k as the file decodes it (LayeredMipCodec.decode_level(k), PyTorch, 8 bits)
  made    level k made from the file's decoded level 0, 8 bits, with a mip filter. Nothing else of the file is read.
  gain    PSNR(made) - PSNR(own), in dB, over the eight channels (ntc.metrics.psnr), both against the same reference level.
          Above 0: the made level is better.

THE FILTER. Two filters, because "the correct filter for each map" has two meanings. Both make level k from the 8-bit level k-1
with a 2x2 box average, and both scale each normal back to length 1 after the average.
  stored  the filter of the reference chain of this repo (ntc.mips.build_mips): color, roughness and AO are averaged as the stored
          values. Every table of the repo, and the training of these files, has this chain as its target. It is the only
          filter for which own and made have the same target, so THE RULE USES THIS ONE. It is also the filter of the note.
  light   the filter that a renderer wants: color is turned from sRGB to linear light, averaged, and turned back (as the
          GPU does for an sRGB texture). Roughness and AO are linear data: averaged as stored. Each of the four normals is
          first scaled to length 1, then they are averaged and scaled again.
          The file was not trained for this chain, so its own levels cannot match it. Two figures are given:
            gain_each  PSNR(made with light, the light chain of the uncompressed maps) - PSNR(own, the stored chain).
                       Each way against its own target. This is the fair one.
            gain_light both against the light chain. It says what a renderer that wants light sees. Not fair to the file.
  Roughness: a renderer can also move the lost normal detail into the roughness (Toksvig, LEAN). Not tested.

THE RULE, written on 25 Dec 2026 before any mip level was made from these files in this experiment.
  With the filter "stored", for each of the levels 1 to 5: the median of the gain over the eight materials (the mean of the 4th and the
  5th value), and the smallest gain of a material.
    YES   the median is above 0.5 dB on each of the levels 1 to 5, AND no material has a gain below -1.0 dB on any of these levels.
    NO    all other cases.
  YES means: on these eight, a v3c file loses nothing that matters when it stores level 0 only and the device makes the rest.
  NO means: that is not true for every material, and the report says on which level and material it fails. The word is about
  quality only. The cost of making a far tile is a separate part (scripts/p43_cost.py) and can rule the idea out alone.
  The word with "light" (gain_each, the same lines) is given next to it. If the two words are different, the first line of the
  report says so. The run is one time. If a fault is found after the first result, the fault, the old result and the new
  result are all reported.

THE NOTE IS SEEN DATA. The note of 15 Dec used the same eight files, the same seed and the same filter. It gives the medians
+1.48, +5.27, +4.82, +1.39 and +1.96 dB for the levels 1 to 5, and made is better on 8, 8, 8, 5 and 5 of the 8. So the first half of
the rule (the medians) is known before this test, and it is no test of anything: if the note is right, it holds. What nobody
has written down is the size of the losses (three materials lose at level 4 and three at level 5), all results with "light",
and the cost. A YES here is not a confirmation on new data. The recipe was developed on these eight materials too. A clean
test needs held-out materials (the 30 of P31), whose files are not on this Mac.

THE CHECKS, before the word. If one fails, the run stops until the cause is known.
  1  Own levels 0 to 5 are within 0.01 dB of the record of each file.
  2  The note is made again: the five medians to two decimals and the five counts. If it does not match, the cause is found and reported.
  3  "stored" gives the same bytes as ntc.mips.build_mips, on the reference and on the decoded level 0, on every level.
  4  Made from the uncompressed level 0, every level is equal to the reference (no error of the path itself).
  5  Levels 0 and 1 of the file do not change when every grid after the first of each layer, and the second decoder, are noise.
     So a file without them can still give levels 0 and 1.

ALSO REPORTED, whatever they show. None of these changes the word.
  - Each material and level, with the PSNR of own and made, and the gain for each map (color, normal, roughness, AO) and the normal angle.
  - Levels 6 to 11 (32x32 and smaller): a file without the grids must make them too.
  - Mips 2 to 5 made from the decoded level 1. Level 1 is in the same grids as level 0 and has a quarter of the texels, so it is the
    cheaper source for a far tile.
  - The file size without the small-level grids and the second decoder, for v3c and v3sc, and each pair of grids by itself.
  - The comparison with Basis and AVIF at the same level-0 PSNR when both sides store level 0 only (from the records of P37 and
    P42, no new encode).
  - The cost of a far tile: how many texels of level 0 (or 1) the device must decode for one 64x64 tile of level k, the time on the
    M5 Pro and the iPhone from the measured decode times (P34, P38), the memory if small levels stay in memory instead, and
    the three camera moves of scripts/cache_sim.py.
  - RTXNTC gets the same treatment only from saved decodes. On 25 Dec none exists on this Mac (three .ntc files of Rock035, no
    images; ntc-cli needs an NVIDIA GPU). So this part is a script and a brief for a pod, and not a result. Until it is done,
    no line may say that made levels are an advantage of v3c over RTXNTC: they can help RTXNTC as much or more.

WHAT I EXPECT (guesses, written before the run, by Claude Opus 5.6). I know the note, the records of the eight files (own
levels 0 to 5) and the bytes of P42.
  - The word: NO. The medians hold, because they are seen data. A material loses more than 1 dB at level 4 or 5.
  - The largest loss is 1.5 to 4 dB. The materials that lose are the ones whose own small levels are far above their level 0:
    Fabric061, Ground054 and Hutong wall. No material loses at levels 1 to 3 (seen: 8 of 8 gain).
  - The losses come from the normal more than from the color.
  - light: each median of gain_each is within 0.3 dB of "stored", and the word is the same.
  - Mips from level 1 are 0.5 to 2 dB worse than from level 0 at the median, and still better than own at levels 2 and 3.
  - Levels 6 to 11: own is better on most of them.
  - Size: 13.7% less (known from P42). Basis with level 0 only against v3c with level 0 only: 1.7 to 1.9 times at the median, where
    whole chains give 2.09.
  - Far tiles: one 64x64 tile of level 4 from level 0 takes more than 10 ms on the iPhone, so making far tiles on demand is not
    usable there, and the small levels must stay in memory. If levels 2 and smaller stay as plain 8-bit texels, they take
    more memory than the whole v3c file.
"""
