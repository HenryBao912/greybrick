# The Unity scene with one to eight materials on an iPhone

iPhone18,2 (Apple A19 Pro GPU), iOS 27.2.1, Unity 6000.3.14f1, screen 2868x1320 at 120 Hz, quality level Medium. Records ui0001, ui0002 and ui0003 of `results/phone/iphone17promax_unity.jsonl`.
State of the phone in the timing parts: thermal state nominal at the start and fair at the worst, battery full, low power mode off, no call, 0 interruptions.
One round (1). The Mac numbers of the same scene are in `results/figures/unity_many_table.md`; the two are not the same picture size.

## GPU time per frame, frames drawn back to back off screen at the screen's size

ms per frame. "cache" is the texel cache of codec A (64,64 decoder) with 628 or 2,512 tiles, stored as RGBA8 or as ASTC 4x4. "ASTC" is the scene with ASTC textures at the same quality.
floor and walls: still camera. walk: the camera goes along the walls and back, every cache starts empty.

| view | materials | ASTC | cache 628, RGBA8 | cache 628, ASTC | cache 2,512, RGBA8 | cache 2,512, ASTC | cache / ASTC, smallest to largest | tiles dropped per frame (the four caches) |
|---|---|---|---|---|---|---|---|---|
| floor | 1 | 0.35 | 1.22 | 1.38 | 1.37 | 1.46 | 3.4x to 4.1x | 0.0, 0.0, 0.0, 0.0 |
| floor | 2 | 0.43 | 2.50 | 2.45 | 1.99 | 2.15 | 4.6x to 5.8x | 3.6, 3.6, 0.0, 0.0 |
| floor | 4 | 0.58 | 4.23 | 4.36 | 2.36 | 2.41 | 4.0x to 7.5x | 5.7, 5.7, 0.0, 0.0 |
| floor | 8 | 0.56 | 4.21 | 4.35 | 2.35 | 2.38 | 4.2x to 7.8x | 5.7, 5.7, 0.0, 0.0 |
| walls | 1 | 0.62 | 1.90 | 2.00 | 1.98 | 2.03 | 3.1x to 3.3x | 0.0, 0.0, 0.0, 0.0 |
| walls | 2 | 0.74 | 2.89 | 3.04 | 2.99 | 3.08 | 3.9x to 4.2x | 0.0, 0.0, 0.0, 0.0 |
| walls | 4 | 0.85 | 4.01 | 4.07 | 3.31 | 3.33 | 3.9x to 4.8x | 0.0, 0.0, 0.0, 0.0 |
| walls | 8 | 0.85 | 4.39 | 4.43 | 3.60 | 3.52 | 4.1x to 5.2x | 0.0, 0.0, 0.0, 0.0 |
| walk | 1 | 0.56 | 2.76 | 2.85 | 1.92 | 1.97 | 3.4x to 5.1x | 0.5, 0.5, 0.0, 0.0 |
| walk | 2 | 0.83 | 8.03 | 8.53 | 3.04 | 3.10 | 3.7x to 10.3x | 11.7, 11.7, 0.0, 0.0 |
| walk | 4 | 0.85 | 8.50 | 8.89 | 6.28 | 6.63 | 7.4x to 10.4x | 13.2, 13.2, 8.6, 8.6 |
| walk | 8 | 0.90 | 9.28 | 9.83 | 6.49 | 6.72 | 7.2x to 10.9x | 15.6, 15.6, 8.6, 8.6 |

A dropped tile is one that the view asked for and the cache had no slot for in that frame: the picture then shows a coarser level there.

## On the screen at 120 Hz

The player's own frames, 600 per row after 200 that are not counted. A frame is late when its interval is more than 1.5 times 8.33 ms.

| view | materials | mode | frame interval median, ms | 99th percentile, ms | late frames of 600 | CPU main thread median, ms |
|---|---|---|---|---|---|---|
| floor | 1 | ASTC | 8.33 | 8.51 | 0 | 0.31 |
| floor | 1 | cache 628, RGBA8 | 8.34 | 8.67 | 0 | 1.27 |
| floor | 1 | cache 628, ASTC | 8.34 | 8.70 | 0 | 1.20 |
| floor | 1 | cache 2,512, RGBA8 | 8.33 | 8.58 | 0 | 1.26 |
| floor | 1 | cache 2,512, ASTC | 8.33 | 8.67 | 0 | 1.31 |
| walls | 1 | ASTC | 8.33 | 8.55 | 0 | 0.34 |
| walls | 1 | cache 628, RGBA8 | 8.33 | 8.58 | 0 | 1.57 |
| walls | 1 | cache 628, ASTC | 8.33 | 8.61 | 0 | 1.46 |
| walls | 1 | cache 2,512, RGBA8 | 8.33 | 8.64 | 0 | 1.55 |
| walls | 1 | cache 2,512, ASTC | 8.33 | 8.56 | 0 | 1.51 |
| walk | 1 | ASTC | 8.33 | 8.49 | 0 | 0.29 |
| walk | 1 | cache 628, RGBA8 | 8.34 | 8.71 | 0 | 1.50 |
| walk | 1 | cache 628, ASTC | 8.33 | 8.93 | 0 | 1.61 |
| walk | 1 | cache 2,512, RGBA8 | 8.33 | 8.68 | 0 | 1.39 |
| walk | 1 | cache 2,512, ASTC | 8.34 | 8.61 | 0 | 1.39 |
| floor | 8 | ASTC | 8.33 | 8.55 | 0 | 0.31 |
| floor | 8 | cache 628, RGBA8 | 8.34 | 9.55 | 0 | 1.32 |
| floor | 8 | cache 628, ASTC | 8.12 | 10.39 | 0 | 1.74 |
| floor | 8 | cache 2,512, RGBA8 | 8.34 | 9.32 | 0 | 1.35 |
| floor | 8 | cache 2,512, ASTC | 8.33 | 8.61 | 0 | 1.25 |
| walls | 8 | ASTC | 8.33 | 8.50 | 0 | 0.29 |
| walls | 8 | cache 628, RGBA8 | 8.33 | 8.62 | 0 | 1.81 |
| walls | 8 | cache 628, ASTC | 8.33 | 8.57 | 0 | 1.78 |
| walls | 8 | cache 2,512, RGBA8 | 8.17 | 9.72 | 0 | 1.96 |
| walls | 8 | cache 2,512, ASTC | 8.26 | 9.72 | 0 | 1.82 |
| walk | 8 | ASTC | 8.33 | 8.57 | 0 | 0.35 |
| walk | 8 | cache 628, RGBA8 | 8.31 | 10.23 | 0 | 1.17 |
| walk | 8 | cache 628, ASTC | 8.34 | 10.52 | 0 | 1.38 |
| walk | 8 | cache 2,512, RGBA8 | 8.31 | 10.41 | 0 | 1.41 |
| walk | 8 | cache 2,512, ASTC | 8.31 | 10.34 | 0 | 1.33 |

Late frames in all 30 rows: 0. The records also hold Unity's GPU frame time (`gpu_ms_*`). It is not in this table: for the cache rows it is near or above the frame interval while no frame is late, so it does not measure GPU work alone on this device.

## The picture

| view | ASTC cache against RGBA8 cache, dB | RGBA8 cache against the ASTC textures, dB | cache complete (RGBA8, ASTC) | steps to fill |
|---|---|---|---|---|
| walls | 40.97 | 36.59 | no, no | 2000, 2000 |
| floor | 44.07 | 40.45 | yes, yes | 101, 101 |

8 materials, a cache of 2512 tiles, filled until 70 feedback pictures in a row ask for nothing new; the lit picture at the screen's size, drawn into a texture and read back; PSNR over the three 8-bit colour values of every pixel (999 = identical); astc textures = ASTC at the same level-0 quality as codec A.
"Not complete" means that after the last step the view still asked for tiles that the cache of 2,512 tiles had no room for.
