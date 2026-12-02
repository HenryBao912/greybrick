using System.IO;
using UnityEngine;

// Loads astcenc's .astc files (one per mip level) into a texture the GPU samples directly.
public static class AstcFile
{
    // folder holds <map>_0.astc, <map>_1.astc, ... one file per mip level.
    // bytes: block data of all levels, without the 16-byte file headers (what the GPU stores).
    public static Texture2D LoadChain(string folder, string map, int levels, out long bytes)
    {
        // .astc header: 4 bytes magic, block size x y z, then width, height, depth as 3 bytes each.
        byte[] first = File.ReadAllBytes(Path.Combine(folder, map + "_0.astc"));
        int block = first[4];
        int size = first[7] | (first[8] << 8) | (first[9] << 16);

        TextureFormat format;
        if (block == 4) format = TextureFormat.ASTC_4x4;
        else if (block == 5) format = TextureFormat.ASTC_5x5;
        else if (block == 6) format = TextureFormat.ASTC_6x6;
        else if (block == 8) format = TextureFormat.ASTC_8x8;
        else if (block == 10) format = TextureFormat.ASTC_10x10;
        else format = TextureFormat.ASTC_12x12;

        // linear = true: no sRGB conversion, the shader gets the decoded bytes as they are.
        var texture = new Texture2D(size, size, format, levels, true);
        bytes = 0;
        for (int level = 0; level < levels; level++)
        {
            byte[] data = level == 0 ? first : File.ReadAllBytes(Path.Combine(folder, map + "_" + level + ".astc"));
            texture.SetPixelData(data, level, 16);     // skip the file header
            bytes += data.Length - 16;
        }
        MaterialSet.SetSampling(texture);
        texture.Apply(false, true);                    // upload as given; free the CPU copy
        return texture;
    }
}
