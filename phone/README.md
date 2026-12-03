# Phone benchmark

The Metal measurements of this repo as an iPhone app: the cost of one decode, and the texel cache loop, each against ASTC in hardware on the same phone.

- `GreybrickBench.swiftpm/Core/` holds the measurements. No AppKit and no UIKit, so the same files run on a Mac.
- `GreybrickBench.swiftpm/App/BenchApp.swift` is the screen: three buttons, the results, a share button.
- `GreybrickBench.swiftpm/Data/` is what the app carries (48 MB). It is not in git; `scripts/phone_export.py` writes it.
- `mac/main.swift` runs the same core from the command line.

## What it runs

**Decode cost** (`Core/DecodeBench.swift`, as `shader/decode_bench.swift`). A 2048x2048 pass with one decode per pixel and with four, for the 64,64, 32,32 and 16,16 decoders, then three ASTC textures sampled by the hardware. 10 warm-up frames, 50 timed frames, GPU time of the command buffer. The image of each decoder is compared with the PyTorch decode on every 4th row.

**Texel cache** (`Core/CacheBench.swift`, as the loop of `shader/cache_demo.swift`). The hutong wall on the ground plane at 1920x1080, three camera moves (walk, run, turn), 64,64 and 32,32 decoders: feedback pass at 1/8 resolution, 32 tiles per frame, a cache of 628 tiles with eviction, a fallback level. Five runs from an empty cache, then one run where every frame is compared with the image that has every tile. Then ASTC with hardware trilinear filtering on the same moves. The last frame of each move is compared with the view computed in Python on every 8th row.

Three things differ from the Mac prototype. The per-pixel lookups are computed on the device, because the prototype's exported lookups are 2 GB per move. The camera move is applied in the shader from three constants per frame. The image with every tile is decoded on the device at the start. The cache texture is 21.5 MB (MB = 2^20 bytes): 17 rows of 38 slots, of which 635 are used. The prototype allocated 38 rows.

## Two states for every time

A GPU sets its clock by how busy it is. A light pass, such as three ASTC samples per pixel, does not make it busy, so its time depends on what ran before it. On the Mac the same ASTC pass over 2048x2048 reads 0.074 ms right after a heavy pass and 0.35 ms after a pause. A decoder pass is heavy and reads the same in both cases. A ratio of a decoder to ASTC is only fair when both are at the same clock, so every pass is timed twice:

- **alone**: the pass by itself, frame after frame, after a pause of 0.5 s that lets the GPU go idle. In the texel cache stage each repeat also starts with 300 frames of the sampling pass, as the prototype does.
- **loaded**: one load pass runs immediately before every timed frame and every warm-up frame (30 of them in the texel cache stage). This is the state of a game, where the rest of the frame keeps the GPU busy.

The load pass is arithmetic only, drawn to its own 1024x1024 target, and it is not timed: it runs to its end, and then the command buffer of the pass under test is committed and timed by itself. (When both were committed together the GPU worked on them at the same time, and a 1.43 ms pass read 5.32 ms behind a 4 ms load.) The amount of work is set on each device so that the load takes about 2 ms there. That size was chosen on the Mac with `out/phone_bench DATA loadtest`: with a load of 1, 2, 4 or 8 ms the ASTC pass read 0.074 to 0.076 ms in 5 of 5 repeats, with 0.5 ms in 2 of 5.

In a record the fields that end in `_loaded` are the loaded state and the fields with the old names are the alone state. `load_pass` gives the size of the load on that device. The texel cache loop decodes and evicts the same tiles in both states (`loaded_same_tiles_as_alone`), and CPU times keep their definition.

## Checked on the Mac (Apple M5 Pro, 2 Dec 2026)

The core, built with `swiftc`, run five times from start to end. Each cell is the median of the five runs, with the lowest and the highest run in brackets. All times in ms. The Mac was in normal use.

Decode cost, 2048x2048:

| | alone | loaded | recorded run of the prototype |
|---|---|---|---|
| 64,64, one decode per pixel | 10.443 (10.417 to 11.042) | 10.418 (10.416 to 10.735) | 10.417 (r1026) |
| 32,32 | 4.198 (4.195 to 4.286) | 4.198 (4.195 to 4.294) | 4.201 (r1086) |
| 16,16 | 1.428 (1.422 to 1.428) | 1.428 (1.422 to 1.429) | 1.424 (r1027) |
| 64,64, four decodes per pixel | 42.664 (42.137 to 44.074) | 43.607 (42.266 to 44.418) | 42.7 (r1028) |
| 32,32, four | 17.070 (17.068 to 17.438) | 17.069 (17.068 to 17.167) | 17.1 (r1088) |
| 16,16, four | 5.871 (5.867 to 6.139) | 5.867 (5.867 to 6.133) | 5.9 (r1029) |
| ASTC in hardware | 0.349 (0.348 to 0.350) | 0.074 (0.074 to 0.075) | 0.120 and 0.149 (r1030, r1089) |

The image of each decoder against the PyTorch decode, in all five runs: 64,64 and 32,32 all checked values within 1 step; 16,16 99.9999% within 1 step, largest difference 2.

One decode per pixel over ASTC, at the same state:

| | loaded over loaded | alone over alone |
|---|---|---|
| 64,64 | 140 (140 to 144) | 30 (30 to 32) |
| 32,32 | 56 (56 to 58) | 12 (12 to 12) |
| 16,16 | 19 (19 to 19) | 4.1 (4.1 to 4.1) |

The recorded prototype runs took ASTC at a state between the two (0.120 and 0.149 ms), which gave the 10 to 87 times of the main write-up. At the full clock of the decoders the ASTC pass takes 0.074 ms, and the ratio is 19 to 140.

Texel cache loop, 1920x1080, per frame:

| | moving, alone | moving, loaded | still, alone | still, loaded | recorded (moving, still) |
|---|---|---|---|---|---|
| 64,64, walk | 0.359 (0.358 to 0.377) | 0.373 (0.369 to 0.402) | 0.220 (0.216 to 0.241) | 0.240 (0.237 to 0.270) | 0.362, 0.211 (r1629) |
| 64,64, run | 0.558 (0.555 to 0.566) | 0.566 (0.566 to 0.569) | 0.220 (0.218 to 0.232) | 0.245 (0.241 to 0.251) | 0.562, 0.217 (r1633) |
| 64,64, turn | 0.424 (0.422 to 0.427) | 0.436 (0.432 to 0.445) | 0.218 (0.214 to 0.221) | 0.244 (0.238 to 0.248) | 0.431, 0.220 (r1637) |
| 32,32, walk | 0.264 (0.262 to 0.274) | 0.283 (0.280 to 0.305) | 0.218 (0.216 to 0.226) | 0.239 (0.235 to 0.252) | |
| 32,32, run | 0.357 (0.355 to 0.361) | 0.374 (0.368 to 0.402) | 0.221 (0.217 to 0.222) | 0.244 (0.239 to 0.380) | |
| 32,32, turn | 0.286 (0.284 to 0.288) | 0.308 (0.306 to 0.311) | 0.216 (0.215 to 0.221) | 0.242 (0.239 to 0.249) | |
| ASTC, walk | 0.150 (0.147 to 0.152) | 0.165 (0.162 to 0.166) | | | 0.153 (r1576) |
| ASTC, run | 0.149 (0.147 to 0.152) | 0.163 (0.163 to 0.166) | | | |
| ASTC, turn | 0.148 (0.147 to 0.153) | 0.164 (0.162 to 0.167) | | | |

CPU time per moving frame: 0.118 to 0.180 ms in both states. Evictions (0, 761, 178) and the frame where the cold start ends (12, 21, 16) are the same in every run and in both states.

Texel cache over ASTC on the same move, at the same state:

| | moving, loaded over loaded | moving, alone over alone | still, loaded over loaded | still, alone over alone |
|---|---|---|---|---|
| 64,64, walk | 2.27 (2.24 to 2.42) | 2.40 (2.36 to 2.53) | 1.47 (1.44 to 1.62) | 1.47 (1.43 to 1.62) |
| 64,64, run | 3.47 (3.41 to 3.50) | 3.74 (3.67 to 3.84) | 1.49 (1.48 to 1.54) | 1.47 (1.44 to 1.57) |
| 64,64, turn | 2.66 (2.61 to 2.73) | 2.87 (2.77 to 2.88) | 1.49 (1.45 to 1.53) | 1.46 (1.40 to 1.48) |
| 32,32, walk | 1.73 (1.69 to 1.84) | 1.77 (1.73 to 1.83) | 1.46 (1.42 to 1.55) | 1.47 (1.43 to 1.49) |
| 32,32, run | 2.27 (2.23 to 2.46) | 2.40 (2.34 to 2.43) | 1.47 (1.45 to 2.32) | 1.48 (1.43 to 1.51) |
| 32,32, turn | 1.89 (1.85 to 1.90) | 1.93 (1.88 to 1.95) | 1.47 (1.45 to 1.54) | 1.46 (1.42 to 1.49) |

What the two states show on the Mac:

- The 2048x2048 ASTC pass is 4.7 times slower alone than loaded. After a pause, its 10 warm-up frames do not bring the GPU to the full clock.
- The 1920x1080 passes are not faster when loaded. Their alone state starts with 300 frames of the same pass, and that is enough here to reach the full clock. Loaded they are 0.01 to 0.03 ms slower. A load pass of only 0.05 ms already adds 0.01 ms to the ASTC pass, and one of 8 ms adds 0.01 to 0.02 ms, so this is the cost of another pass between two frames, not the clock.
- The texel cache against ASTC is therefore about the same in both states: 1.5 times while still; while moving, 1.7 to 3.5 times in the loaded state and 1.7 to 3.8 times alone.

A phone can behave differently in each of these three points. That is why its records carry both states.

- Lookups against the Python export, all 61 frames of all three moves: the same pixels hit, the same mip level, and u and v within 0.125 level-0 texels, which is at most 0.00025 texel of the pixel's own level.
- Last frame of each move against the full Python view (`scripts/phone_export.py check`, on the fifth run): 99.9993% to 99.9999% of values within 1 step, largest difference 2, the same as the prototype's recorded checks (r1582 to r1591).

These Mac runs are r1655 to r1734 in `results/runs.jsonl`.

## How long a run takes

On the Mac "Both" takes about 1 minute: 17 s for the decode stage and 41 s for the texel cache stage, both states included. The loaded state adds about 12 s of load passes (5,835 of them), and that part is the same on every device, because the load is sized to 2 ms there. The rest of the decode stage is GPU time of the decoders (about 10 s on the Mac). With a phone GPU 5 to 10 times slower than the M5 Pro, and a CPU that is somewhat slower for the image checks, the estimate for "Both" on a phone is 3 to 5 minutes. The loaded state uses the same number of timed frames as the alone state. That was the estimate before the first phone run. The iPhone 17 Pro Max took about 2 minutes (r1735 to r1750 and r1751 to r1766, 1 min 55 s each).

## On the phone (iPhone 17 Pro Max, A19 Pro, iOS 27.2.1, 2 Dec 2026)

Release build made with `xcodebuild`, installed with `devicectl`, started from the home screen, cable disconnected, Low Power Mode off, case off. Two runs of "Both", about five minutes apart. Records r1735 to r1750 and r1751 to r1766; the raw files are `results/phone/iphone17promax_run1.jsonl` and `_run2.jsonl`. Each cell gives run 1, run 2.

| loaded state, ms | run 1 | run 2 |
|---|---|---|
| 64,64, one decode per pixel, 2048x2048 | 41.40 | 40.47 |
| 32,32 | 18.03 | 18.23 |
| 16,16 | 5.99 | 6.06 |
| ASTC, 2048x2048 (median; fastest frame) | 0.366; 0.284 | 0.367; 0.310 |
| cache 64,64, moving: walk, run, turn | 1.258, 2.118, 1.496 | 1.243, 2.094, 1.480 |
| cache 32,32, moving: walk, run, turn | 1.046, 1.345, 1.116 | 1.019, 1.319, 1.109 |
| cache, still (six rows) | 0.891 to 0.934 | 0.876 to 0.924 |
| ASTC on the plane view: walk, run, turn | 0.547, 0.542, 0.543 | 0.522, 0.519, 0.518 |
| CPU per moving frame, 64,64: walk, run, turn (alone state) | 0.864, 1.155, 0.946 | 0.862, 1.155, 0.945 |

- Alone state: ASTC reads 1.079 ms at 2048x2048 and 1.23 to 1.27 ms on the plane view in both runs. The cache loop is nearly the same in both states (still 0.86 to 0.90 ms alone), so alone over alone the cache looks cheaper than ASTC. That is the clock state and not a result; the comparison to quote is loaded over loaded.
- The load pass measured 1.5 and 1.6 ms where 2 ms was the target, and the loaded ASTC time at 2048x2048 moved between 0.28 and 0.57 ms inside one run. The phone's GPU clock is not pinned as well as the laptop's.
- Image checks: 64,64 and 32,32 are within 1 step of the PyTorch decode on all checked values; 16,16 on 99.9999%, largest difference 2. The last frame of each move is within 1 step of the Python view on 99.9993% to 99.9999% of the checked values, largest difference 2. Tiles, evictions (0, 761, 178) and cold-start frames (12, 21, 16) are the same as on the Mac.
- Thermal state: "nominal" before and after every record of run 1; run 2 reached "fair". The times did not change with it.

## Not tested

One phone and two short runs. The view is 1920x1080 off screen, not the phone's own screen. No long session, no power draw, no other phone.

## Steps

```
.venv/bin/python scripts/phone_export.py export            # writes Data/ from the trained files in out/
swiftc -O phone/GreybrickBench.swiftpm/Core/*.swift phone/mac/main.swift -o out/phone_bench
out/phone_bench phone/GreybrickBench.swiftpm/Data decode   # the Mac check, stage 1, both states
out/phone_bench phone/GreybrickBench.swiftpm/Data cache 5 out/phone_dump
.venv/bin/python scripts/phone_export.py check out/phone_dump
out/phone_bench phone/GreybrickBench.swiftpm/Data loadtest 0.5,1,2,4,8   # how the size of the load pass was chosen
```

`export` needs three trained files: `out/hutong_wall_A2_4.03bpp`, `out/hutong_wall_A2c32_4.03bpp` (mip 0, two decoders) and `out/hutong_wall_Amip2c32_d2_4.57bpp` (full chain, two decoders). A second argument names another folder that holds `out/`.

On the phone:

1. Open `phone/GreybrickBench.swiftpm` in Xcode. Pick your team in the tab Signing & Capabilities. Xcode writes the team into `Package.swift`; keep that change out of git.
2. Connect the phone, turn on Developer Mode, select it as the run destination, press Run.
3. Low Power Mode off, other apps closed, the phone cool. Press "Both" and keep the app in front. The iPhone 17 Pro Max took about 2 minutes. Each line on the screen gives the alone state first and the loaded state after the bar.
4. Press "Share results" and send `phone_runs.jsonl` to the Mac.
5. `scripts/phone_export.py add phone_runs.jsonl` puts the lines in the run record.

Every record carries the phone model, the system version, the thermal state before and after, and whether Low Power Mode was on. A run whose thermal state is "serious" or "critical" should be repeated.
