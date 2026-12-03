using UnityEngine;

// One way to hold the wall's material on the GPU: three textures plus the sizes shown on screen.
public class MaterialSet
{
    public string name;
    public int size;            // level-0 texels per side
    public Texture color;       // rgb = colour, stored in sRGB
    public Texture normal;      // rgb = normal xyz, or (ASTC normal mode) X in R and Y in A
    public Texture mask;        // r = AO, g = roughness
    public bool normalInRA;     // true for ASTC: the shader rebuilds Z
    public long fileBytes;      // bytes of the file(s), full mip chain
    public long gpuBytes;       // GPU memory this mode needs by itself (computed from the formats)
    public string gpuNote;      // what those GPU bytes are
    public double decodeMs = -1;   // codec A only: time of the decode at load

    // Per-pixel mode only: no textures; the shader reads the latents and weights directly.
    public bool perPixel;
    public CodecFile file;
    public ComputeBuffer cells, weights;

    // Texel cache mode only: no decoded texture; the latents, the weights and a cache of fixed size.
    public TexelCache cache;

    // Every texture is sampled the same way, so the modes differ only in their data.
    public static void SetSampling(Texture t)
    {
        t.filterMode = FilterMode.Trilinear;
        t.wrapMode = TextureWrapMode.Repeat;
        t.anisoLevel = 1;
    }

    // Texels of a full mip chain: size^2 + (size/2)^2 + ... + 1.
    public static long ChainTexels(int size)
    {
        long texels = 0;
        for (int s = size; s >= 1; s /= 2) texels += (long)s * s;
        return texels;
    }
}
