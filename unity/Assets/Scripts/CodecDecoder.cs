using System.Diagnostics;
using UnityEngine;
using UnityEngine.Rendering;

// Decode at load: runs the compute shader once per mip level and leaves three ordinary textures.
public static class CodecDecoder
{
    // Returns the colour, normal and mask textures, each with its full mip chain.
    // milliseconds: wall-clock time of the whole decode (upload of latents and weights,
    // one dispatch per mip level, and waiting until the GPU has finished).
    public static RenderTexture[] Decode(CodecFile file, ComputeShader shader, out double milliseconds)
    {
        // The shader has the network shape written into it (CodecDecode.hlsl).
        CheckShape(file);

        var clock = Stopwatch.StartNew();

        ComputeBuffer cells, weights;
        Upload(file, out cells, out weights);

        var targets = new RenderTexture[3];   // colour, normal, mask
        for (int i = 0; i < 3; i++) targets[i] = NewTarget(file.size);

        int kernel = shader.FindKernel("Decode");
        shader.SetBuffer(kernel, "Cells", cells);
        shader.SetBuffer(kernel, "Weights", weights);
        Bind(shader, file);

        // One dispatch per mip level. Every level is decoded by the network, none is made by downsampling.
        for (int level = 0; level < file.levels; level++)
        {
            int size = file.size >> level;
            shader.SetInt("Level", level);
            shader.SetInt("LevelSize", size);
            shader.SetTexture(kernel, "OutColor", targets[0], level);
            shader.SetTexture(kernel, "OutNormal", targets[1], level);
            shader.SetTexture(kernel, "OutMask", targets[2], level);
            int groups = (size + 7) / 8;      // thread groups of 8x8 texels
            shader.Dispatch(kernel, groups, groups, 1);
        }

        // Dispatch only queues the work. Reading back the last level (1x1) waits until all of it is done.
        AsyncGPUReadback.Request(targets[2], file.levels - 1).WaitForCompletion();
        milliseconds = clock.Elapsed.TotalMilliseconds;

        // The latents and weights are not needed any more: the GPU now holds only the decoded textures.
        cells.Release();
        weights.Release();
        return targets;
    }

    // The shaders have the network shape written into them: CodecDecode.hlsl the first recipe, CodecDecodeV2.hlsl v2 and v3c.
    public static void CheckShape(CodecFile file)
    {
        bool first = !file.layered && file.inputs == 56 && file.levels == 12 && file.channels == 8
            && file.hidden.Length == 2 && file.hidden[0] == 64 && file.hidden[1] == 64;
        if (!first && !file.IsFrozenV2())
            throw new System.InvalidOperationException("the file does not match a network shape in CodecDecode.hlsl or CodecDecodeV2.hlsl");
    }

    // The values of one file that the decoder reads, and the keyword that picks its decoder. Call it before every
    // dispatch of a compute shader that decodes this file (the buffers Cells and Weights are set by the caller).
    public static void Bind(ComputeShader shader, CodecFile file)
    {
        shader.SetInt("TextureSize", file.size);
        shader.SetInt("Bits", file.bits);
        shader.SetInt("LowBits", file.lowBits);
        shader.SetInt("Layer1Start", file.layer1Start);
        shader.SetInt("WeightsFar", file.weightsFar);
        shader.SetInt("Layer0FineFrom", file.layer0FineFrom);
        if (file.layered) shader.EnableKeyword("CODEC_V2"); else shader.DisableKeyword("CODEC_V2");
    }

    // The same for a material whose shader decodes in every pixel (Wall.shader, PER_PIXEL_DECODE).
    public static void Bind(Material material, CodecFile file)
    {
        material.SetInt("TextureSize", file.size);
        material.SetInt("Bits", file.bits);
        material.SetInt("LowBits", file.lowBits);
        material.SetInt("Layer1Start", file.layer1Start);
        material.SetInt("WeightsFar", file.weightsFar);
        material.SetInt("Layer0FineFrom", file.layer0FineFrom);
        if (file.layered) material.EnableKeyword("CODEC_V2"); else material.DisableKeyword("CODEC_V2");
    }

    // Uploads the packed latent cells and the weights. Also used by the per-pixel mode and the texel cache, which keep them.
    // The weights go up as 32-bit floats (33 kB; the file stores them as FP16, 17 kB).
    public static void Upload(CodecFile file, out ComputeBuffer cells, out ComputeBuffer weights)
    {
        cells = new ComputeBuffer(file.packed.Length, 4);       // two cells of grid 0, or one of a smaller grid, per uint
        cells.SetData(file.packed);
        weights = new ComputeBuffer(file.weights.Length, 4);    // 4 bytes per weight
        weights.SetData(file.weights);
    }

    // An RGBA8 texture with a mip chain that a compute shader may write to.
    // Linear (no sRGB conversion): the bytes the shader writes are the bytes that are stored.
    static RenderTexture NewTarget(int size)
    {
        var t = new RenderTexture(size, size, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
        t.useMipMap = true;
        t.autoGenerateMips = false;     // the mips come from the decoder
        t.enableRandomWrite = true;
        MaterialSet.SetSampling(t);
        t.Create();
        return t;
    }
}
