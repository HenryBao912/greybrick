using System.Collections.Generic;
using System.IO;
using UnityEngine;

// Builds the versions of the wall that the demo switches between: five, or six with the texel cache.
// In every texture, row 0 is the top of the image (the order of the files and of the decoder).
public static class MaterialSets
{
    // cacheShader and feedbackShader: TexelCache.compute and CacheFeedback.shader. Without them there is no sixth mode
    // (the quality check reads textures back and has no use for it).
    // codecFolder: the folder of the codec A file, if it is not `folder` (the v2 file of the same wall).
    public static List<MaterialSet> LoadAll(string folder, ComputeShader decodeShader,
                                            ComputeShader cacheShader = null, Shader feedbackShader = null, string codecFolder = null)
    {
        var sets = new List<MaterialSet>();
        var file = CodecFile.Load(codecFolder ?? folder);
        long rgba8Chain = MaterialSet.ChainTexels(file.size) * 4;   // bytes of one RGBA8 texture with mips

        // 1. Original: the uncompressed mip chain that ASTC and codec A were given to compress.
        var original = new MaterialSet();
        original.name = "Original";
        LoadOriginal(Path.Combine(folder, "original"), file.size, file.levels, original);
        original.fileBytes = MaterialSet.ChainTexels(file.size) * 8;   // 8 channels x 8 bits, with mips
        original.gpuBytes = 3 * rgba8Chain;
        original.gpuNote = "3 x RGBA8";
        sets.Add(original);

        // 2 and 3. ASTC: stays compressed on the GPU, the hardware decodes while sampling.
        sets.Add(Astc("ASTC, same size", Path.Combine(folder, "astc_same_size"), file.levels));
        sets.Add(Astc("ASTC, same quality", Path.Combine(folder, "astc_same_quality"), file.levels));

        // 4. Codec A: decoded once, now, by the compute shader. After that it is three ordinary textures.
        var codec = new MaterialSet();
        codec.name = "Codec A";
        RenderTexture[] decoded = CodecDecoder.Decode(file, decodeShader, out codec.decodeMs);
        codec.color = decoded[0];
        codec.normal = decoded[1];
        codec.mask = decoded[2];
        codec.fileBytes = file.latentBytes + file.weightBytes;
        codec.gpuBytes = 3 * rgba8Chain;
        codec.gpuNote = "3 x RGBA8";
        sets.Add(codec);

        // 5. Codec A with no decoded texture at all: the wall shader runs the decoder in every pixel, every frame.
        // The GPU holds only the latents and the weights. This is the cost the texel cache exists to avoid.
        var perPixel = new MaterialSet();
        perPixel.name = "Codec A, per pixel";
        perPixel.perPixel = true;
        perPixel.file = file;
        CodecDecoder.Upload(file, out perPixel.cells, out perPixel.weights);
        perPixel.fileBytes = codec.fileBytes;
        perPixel.gpuBytes = file.GpuBytes;
        perPixel.gpuNote = "latents + weights";
        sets.Add(perPixel);

        // 6. Codec A with the texel cache: the latents, the weights and a cache texture of fixed size. Each texel is
        // decoded once when it comes into view; the hardware filters the cache. GPU memory is set when the screen
        // size is known (the feedback picture depends on it); 1920x1080 here.
        if (cacheShader != null && feedbackShader != null)
        {
            var cached = new MaterialSet();
            cached.name = "Codec A, texel cache";
            cached.file = file;
            cached.cache = new TexelCache(file, cacheShader, feedbackShader);
            cached.fileBytes = codec.fileBytes;
            cached.gpuBytes = cached.cache.GpuBytes(1920, 1080);
            cached.gpuNote = "latents + weights + cache";
            sets.Add(cached);

            // 7. The same with the compressed cache: the tiles are stored as ASTC 4x4, 3 bytes per texel and not 8.
            // The picture is no longer the one of mode 4: the tiles are compressed a second time.
            var compressed = new MaterialSet();
            compressed.name = "Codec A, texel cache, ASTC";
            compressed.file = file;
            compressed.cache = new TexelCache(new[] { file }, cacheShader, feedbackShader, TexelCache.Capacity, true);
            compressed.fileBytes = codec.fileBytes;
            compressed.gpuBytes = compressed.cache.GpuBytes(1920, 1080);
            compressed.gpuNote = "latents + weights + ASTC cache";
            sets.Add(compressed);
        }
        foreach (MaterialSet set in sets) set.size = file.size;
        return sets;
    }

    static MaterialSet Astc(string name, string folder, int levels)
    {
        var set = new MaterialSet();
        set.name = name;
        long color, normal, mask;
        set.color = AstcFile.LoadChain(folder, "color", levels, out color);
        set.normal = AstcFile.LoadChain(folder, "normal", levels, out normal);
        set.mask = AstcFile.LoadChain(folder, "packed", levels, out mask);
        set.normalInRA = true;                         // astcenc -normal keeps X and Y only
        set.fileBytes = color + normal + mask;
        set.gpuBytes = set.fileBytes;                  // the GPU stores the same blocks
        set.gpuNote = "ASTC blocks";
        return set;
    }

    // folder holds level0.u8, level1.u8, ...: 8 bytes per texel (colour 3, normal 3, roughness, AO).
    // Each level is split into the three RGBA8 textures the wall shader reads.
    static void LoadOriginal(string folder, int size, int levels, MaterialSet set)
    {
        var color = new Texture2D(size, size, TextureFormat.RGBA32, levels, true);    // true: no sRGB conversion
        var normal = new Texture2D(size, size, TextureFormat.RGBA32, levels, true);
        var mask = new Texture2D(size, size, TextureFormat.RGBA32, levels, true);
        for (int level = 0; level < levels; level++)
        {
            byte[] raw = File.ReadAllBytes(Path.Combine(folder, "level" + level + ".u8"));
            int texels = raw.Length / 8;
            var c = new byte[texels * 4];
            var n = new byte[texels * 4];
            var m = new byte[texels * 4];
            for (int i = 0; i < texels; i++)
            {
                c[4 * i + 0] = raw[8 * i + 0]; c[4 * i + 1] = raw[8 * i + 1]; c[4 * i + 2] = raw[8 * i + 2]; c[4 * i + 3] = 255;
                n[4 * i + 0] = raw[8 * i + 3]; n[4 * i + 1] = raw[8 * i + 4]; n[4 * i + 2] = raw[8 * i + 5]; n[4 * i + 3] = 255;
                m[4 * i + 0] = raw[8 * i + 7];   // AO in R
                m[4 * i + 1] = raw[8 * i + 6];   // roughness in G
                m[4 * i + 3] = 255;
            }
            color.SetPixelData(c, level);
            normal.SetPixelData(n, level);
            mask.SetPixelData(m, level);
        }
        foreach (Texture2D t in new[] { color, normal, mask })
        {
            MaterialSet.SetSampling(t);
            t.Apply(false, true);                      // upload as given; free the CPU copy
        }
        set.color = color;
        set.normal = normal;
        set.mask = mask;
    }
}
