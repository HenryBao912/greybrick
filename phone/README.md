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

## Checked on the Mac (Apple M5 Pro, 2 Dec 2026)

The core, built with `swiftc`, against the recorded runs:

| | this code | recorded run |
|---|---|---|
| 64,64, one decode per pixel | 10.417 ms, all checked values within 1 step | 10.417 ms (r1026) |
| 32,32 | 4.194 ms | 4.201 ms (r1086) |
| 16,16 | 1.424 ms | 1.424 ms (r1027) |
| ASTC | 0.078 ms | 0.120 and 0.149 ms (r1030, r1089) |
| cache, 64,64, walk: moving, still, CPU | 0.352, 0.213, 0.122 ms | 0.362, 0.211, 0.135 ms (r1629) |
| cache, 64,64, run | 0.558, 0.221, 0.176 ms, 761 evictions | 0.562, 0.217, 0.189 ms, 761 evictions (r1633) |
| cache, 64,64, turn | 0.425, 0.217, 0.142 ms, 178 evictions | 0.431, 0.220, 0.153 ms, 178 evictions (r1637) |
| ASTC on the plane view | 0.146 ms | 0.153 ms (r1576) |

- Lookups against the Python export, all 61 frames of all three moves: the same pixels hit, the same mip level, and u and v within 0.125 level-0 texels, which is at most 0.00025 texel of the pixel's own level.
- Last frame of each move against the full Python view (`scripts/phone_export.py check`): 99.9993% to 99.9999% of values within 1 step, largest difference 2, the same as the prototype's recorded checks (r1582 to r1591).

These Mac runs are not in `results/runs.jsonl`.

## Not tested

No iOS build was made: this Mac has no Xcode. `Package.swift` has never been opened by Xcode, the app has never run on a phone, and the place where the app finds `Data/` at run time is not confirmed. The screen (`App/BenchApp.swift`) only passes a type check against the macOS SDK.

## Steps

```
.venv/bin/python scripts/phone_export.py export            # writes Data/ from the trained files in out/
swiftc -O phone/GreybrickBench.swiftpm/Core/*.swift phone/mac/main.swift -o out/phone_bench
out/phone_bench phone/GreybrickBench.swiftpm/Data decode   # the Mac check, stage 1
out/phone_bench phone/GreybrickBench.swiftpm/Data cache 5 out/phone_dump
.venv/bin/python scripts/phone_export.py check out/phone_dump
```

`export` needs three trained files: `out/hutong_wall_A2_4.03bpp`, `out/hutong_wall_A2c32_4.03bpp` (mip 0, two decoders) and `out/hutong_wall_Amip2c32_d2_4.57bpp` (full chain, two decoders). A second argument names another folder that holds `out/`.

On the phone:

1. Open `phone/GreybrickBench.swiftpm` in Xcode. In the app settings pick your team.
2. Connect the phone, turn on Developer Mode, select it as the run destination, press Run.
3. Low Power Mode off, other apps closed, the phone cool. Press "Both" and keep the app in front. It takes a few minutes.
4. Press "Share results" and send `phone_runs.jsonl` to the Mac.
5. `scripts/phone_export.py add phone_runs.jsonl` puts the lines in the run record.

Every record carries the phone model, the system version, the thermal state before and after, and whether Low Power Mode was on. A run whose thermal state is "serious" or "critical" should be repeated.
