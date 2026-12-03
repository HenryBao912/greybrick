# Other projects

Read on 2 Dec 2026, from each project's own pages. The table gives what each one reports and does not rank them. I ran only RTXNTC myself; that result is in the README, section "Against RTXNTC".

| Project | What it is | Baseline it reports | Filtering at runtime |
|---|---|---|---|
| [NVIDIA RTXNTC](https://github.com/NVIDIA-RTX/RTXNTC) | The production SDK, with a CUDA compressor | BCn: 2.5 MB against 12 MB for a 2K material | Stochastic filtering with a denoiser or DLSS; a feedback mode that decodes visible tiles to BCn (DX12) |
| [Intel TSNC sample](https://github.com/GameTechDev/TextureSetNeuralCompressionSample) | Latents stored as BC1 textures, small MLP | Uncompressed and BC, with FLIP | The hardware filters the latents |
| [richgel999/nntc](https://github.com/richgel999/nntc) | No network: two texture samples and one small matrix per pixel | Not stated | Full hardware filtering |
| [adprogit/mini_neural_texture_compr](https://github.com/adprogit/mini_neural_texture_compr) | PyTorch and WebGPU rebuild of the NVIDIA paper | Downsampling at equal rate, one material | Bilinear, mip 0 only |
| [bhouston/three-ntc](https://github.com/bhouston/three-ntc) | three.js loader and in-browser trainer | No quality numbers | Not described |
| [mmathew23/neural-compression-textures](https://github.com/mmathew23/neural-compression-textures) | PyTorch rebuild of the NVIDIA paper | No numbers | Python only |

What this repo adds to that list:

- ASTC as the baseline, with a strong encode: `-exhaustive`, five texture layouts, every mix of the six square block sizes, a full mip chain. Three seeds of codec A. None of the pages above compares with ASTC.
- Decode on feedback with an uncompressed cache (the texel cache), built in Metal on a laptop and a phone and in Unity, with its costs measured. It needs no TAA and no denoiser.
- A run record for every number, tables per material, and the results that went against the codec.

What the others have and this repo does not: fast compression (RTXNTC took 13 to 20 s per material on an RTX 4080 for the eight development materials; this takes about five minutes on the same card or on an Apple M5 Pro), BCn output, latents the hardware can filter (Intel, nntc), and a maintained SDK.

[Back to the README](../README.md)
