using System.Collections.Generic;
using System.IO;
using Unity.Collections;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

// Stage 1 of the compressed texel cache: the ASTC blocks that TexelCache.compute makes for real tiles.
// For each of the eight materials, 12 tiles (6 of level 0, 3 of level 1, 2 of level 2, 1 of level 3) are decoded
// twice: into the RGBA8 cache (the tile as it is before the second compression) and into the ASTC cache.
// Written to unity/Build/astc_check/ for unity/Checks/astc_tile_check.py, one set of files per tile:
//   <tile>.blocks   the blocks as the compute shader wrote them: 17 rows of 51 blocks of 16 bytes
//   <tile>.gpu      the ASTC slot as the hardware decodes it: 68 rows of 204 texels, RGBA8, point sampled
//   <tile>.a, .b    the RGBA8 slot: 66 rows of 66 texels, RGBA8 (a: colour, normal x; b: normal y, z, roughness, AO)
// The script then decodes the blocks with astcenc and scores everything. Nothing is logged here; the script logs.
//   Unity -batchmode -projectPath unity -executeMethod AstcEncodeCheck.Run -quit
public static class AstcEncodeCheck
{
    // level, tile x, tile y
    static readonly int[,] Picks = { { 0, 0, 0 }, { 0, 5, 9 }, { 0, 13, 22 }, { 0, 31, 31 }, { 0, 20, 3 }, { 0, 8, 27 },
                                     { 1, 2, 3 }, { 1, 9, 12 }, { 1, 15, 15 }, { 2, 1, 6 }, { 2, 7, 2 }, { 3, 3, 1 } };

    [MenuItem("Demo/ASTC Encode Check")]
    public static void Run()
    {
        var cacheShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/TexelCache.compute");
        var probeShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Editor/AstcProbe.compute");
        var feedbackShader = AssetDatabase.LoadAssetAtPath<Shader>("Assets/Shaders/CacheFeedback.shader");
        string outFolder = Path.GetFullPath(Path.Combine(Application.dataPath, "../Build/astc_check"));
        if (Directory.Exists(outFolder)) Directory.Delete(outFolder, true);
        Directory.CreateDirectory(outFolder);
        var names = new List<string>();
        var clock = new System.Diagnostics.Stopwatch();
        double plainMs = 0, astcMs = 0;
        int rounds = 0;

        for (int m = 0; m < ManyDemo.Names.Length; m++)
        {
            string folder = Path.Combine(Path.Combine(Application.streamingAssetsPath, "materials"), ManyDemo.Names[m]);
            var file = new[] { CodecFile.Load(folder) };
            var plain = new TexelCache(file, cacheShader, feedbackShader, 64, false);
            var astc = new TexelCache(file, cacheShader, feedbackShader, 64, true);
            var tiles = new List<int>();
            for (int i = 0; i < Picks.GetLength(0); i++) tiles.Add(plain.TileNumber(0, Picks[i, 0], Picks[i, 1], Picks[i, 2]));
            tiles.Sort();
            plain.DecodeNow(new List<int>(tiles));
            astc.DecodeNow(new List<int>(tiles));

            // The blocks of the 12 tiles, in rising order of the tile numbers.
            // An integer texture cannot be read back directly, so a small kernel copies it into a buffer first.
            RenderTexture blockTexture = astc.BlockTexture;
            var copy = new ComputeBuffer(blockTexture.width * blockTexture.height, 16);
            int k = probeShader.FindKernel("CopyToBuffer");
            probeShader.SetInt("BlocksPerRow", blockTexture.width);
            probeShader.SetTexture(k, "Source", blockTexture);
            probeShader.SetBuffer(k, "Blocks", copy);
            probeShader.Dispatch(k, (blockTexture.width + 7) / 8, (blockTexture.height + 7) / 8, 1);
            AsyncGPUReadbackRequest request = AsyncGPUReadback.Request(copy);
            request.WaitForCompletion();
            NativeArray<byte> blocks = request.GetData<byte>();
            int tileBytes = TexelCache.AstcMaps * TexelCache.AstcBlocks * TexelCache.AstcBlocks * 16;
            for (int j = 0; j < tiles.Count; j++)
            {
                string name = ManyDemo.Names[m] + "_L" + LevelOf(tiles[j], plain, m) + "_" + j;
                names.Add(name);
                File.WriteAllBytes(Path.Combine(outFolder, name + ".blocks"), blocks.GetSubArray(j * tileBytes, tileBytes).ToArray());
                File.WriteAllBytes(Path.Combine(outFolder, name + ".gpu"), Region(astc.cacheAstc, astc.SlotRect(tiles[j])));
                File.WriteAllBytes(Path.Combine(outFolder, name + ".a"), Region(plain.cacheA, plain.SlotRect(tiles[j])));
                File.WriteAllBytes(Path.Combine(outFolder, name + ".b"), Region(plain.cacheB, plain.SlotRect(tiles[j])));
            }
            copy.Release();

            // The cost of 32 tiles in one frame, both ways, wall-clock until the GPU has done them. 20 rounds.
            var probe = new RenderTexture(1, 1, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
            var many = new List<int>();
            for (int i = 0; i < TexelCache.Budget; i++) many.Add(plain.TileNumber(0, 0, i, 16));
            for (int r = 0; r < 20; r++)
            {
                plain.Reset();
                astc.Reset();
                Sync(plain.cacheA, probe);
                clock.Restart();
                plain.DecodeNow(new List<int>(many));
                Sync(plain.cacheA, probe);
                plainMs += clock.Elapsed.TotalMilliseconds;
                Sync(astc.cacheAstc, probe);
                clock.Restart();
                astc.DecodeNow(new List<int>(many));
                Sync(astc.cacheAstc, probe);
                astcMs += clock.Elapsed.TotalMilliseconds;
                rounds++;
            }
            probe.Release();
            plain.Release();
            astc.Release();
        }
        File.WriteAllText(Path.Combine(outFolder, "tiles.json"),
            "{\"device\": \"" + SystemInfo.graphicsDeviceName + "\", \"unity\": \"" + Application.unityVersion + "\", "
            + "\"tiles_per_material\": " + Picks.GetLength(0) + ", "
            + "\"ms_for_32_tiles_rgba8_mean\": " + RunLog.Num(plainMs / rounds) + ", \"ms_for_32_tiles_astc_mean\": " + RunLog.Num(astcMs / rounds)
            + ", \"timing_rounds\": " + rounds + ", \"tiles\": [\"" + string.Join("\", \"", names) + "\"]}");
        Debug.Log("AstcEncodeCheck wrote " + names.Count + " tiles to " + outFolder);
    }

    // The whole of level 0 of every material through the GPU encoder: 1,024 tiles, 32 at a time. Written to
    // unity/Build/astc_check/<material>.level0.blocks: for each tile, row by row of the level, its 17 rows of 51
    // blocks. unity/Checks/astc_cache_quality.py decodes them with astcenc and scores the level against the
    // original and against the decode before the second compression.
    //   Unity -batchmode -projectPath unity -executeMethod AstcEncodeCheck.Level0 -quit
    [MenuItem("Demo/ASTC Encode Check, level 0")]
    public static void Level0()
    {
        var cacheShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/TexelCache.compute");
        var probeShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Editor/AstcProbe.compute");
        var feedbackShader = AssetDatabase.LoadAssetAtPath<Shader>("Assets/Shaders/CacheFeedback.shader");
        string outFolder = Path.GetFullPath(Path.Combine(Application.dataPath, "../Build/astc_check"));
        Directory.CreateDirectory(outFolder);
        int tileBytes = TexelCache.AstcMaps * TexelCache.AstcBlocks * TexelCache.AstcBlocks * 16;
        for (int m = 0; m < ManyDemo.Names.Length; m++)
        {
            string folder = Path.Combine(Path.Combine(Application.streamingAssetsPath, "materials"), ManyDemo.Names[m]);
            var file = new[] { CodecFile.Load(folder) };
            var astc = new TexelCache(file, cacheShader, feedbackShader, TexelCache.Budget, true);
            RenderTexture blockTexture = astc.BlockTexture;
            var copy = new ComputeBuffer(blockTexture.width * blockTexture.height, 16);
            int k = probeShader.FindKernel("CopyToBuffer");
            probeShader.SetInt("BlocksPerRow", blockTexture.width);
            int perSide = file[0].size / TexelCache.Tile;
            using (var stream = new FileStream(Path.Combine(outFolder, ManyDemo.Names[m] + ".level0.blocks"), FileMode.Create))
            {
                for (int ty = 0; ty < perSide; ty++)
                {
                    astc.Reset();
                    var tiles = new List<int>();
                    for (int tx = 0; tx < perSide; tx++) tiles.Add(astc.TileNumber(0, 0, tx, ty));
                    astc.DecodeNow(tiles);
                    probeShader.SetTexture(k, "Source", blockTexture);
                    probeShader.SetBuffer(k, "Blocks", copy);
                    probeShader.Dispatch(k, (blockTexture.width + 7) / 8, (blockTexture.height + 7) / 8, 1);
                    AsyncGPUReadbackRequest request = AsyncGPUReadback.Request(copy);
                    request.WaitForCompletion();
                    byte[] bytes = request.GetData<byte>().ToArray();
                    stream.Write(bytes, 0, perSide * tileBytes);
                }
            }
            copy.Release();
            astc.Release();
        }
        Debug.Log("AstcEncodeCheck wrote level 0 of " + ManyDemo.Names.Length + " materials to " + outFolder);
    }

    // Does it cost more to decode tiles of several materials in one frame than as many tiles of one material?
    // 8 tiles of level 0, either all of material 0 or one of each of the 8 materials, both kinds of cache,
    // 60 rounds each, wall-clock until the GPU is done. Printed to the log only.
    //   Unity -batchmode -projectPath unity -executeMethod AstcEncodeCheck.Mixed -quit
    public static void Mixed()
    {
        var cacheShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/TexelCache.compute");
        var feedbackShader = AssetDatabase.LoadAssetAtPath<Shader>("Assets/Shaders/CacheFeedback.shader");
        var files = new CodecFile[ManyDemo.Names.Length];
        for (int m = 0; m < files.Length; m++)
            files[m] = CodecFile.Load(Path.Combine(Path.Combine(Application.streamingAssetsPath, "materials"), ManyDemo.Names[m]));
        var probe = new RenderTexture(1, 1, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
        var clock = new System.Diagnostics.Stopwatch();
        foreach (bool compressed in new[] { false, true })
        {
            var cache = new TexelCache(files, cacheShader, feedbackShader, 64, compressed);
            Texture texture = compressed ? (Texture)cache.cacheAstc : cache.cacheA;
            foreach (bool mixed in new[] { false, true, false, true })
            {
                var times = new List<double>();
                for (int r = 0; r < 60; r++)
                {
                    cache.Reset();
                    var tiles = new List<int>();
                    for (int i = 0; i < 8; i++) tiles.Add(cache.TileNumber(mixed ? i : 0, 0, (r + i) % 32, (3 * r + i) % 32));
                    Sync(texture, probe);
                    clock.Restart();
                    cache.DecodeNow(tiles);
                    Sync(texture, probe);
                    times.Add(clock.Elapsed.TotalMilliseconds);
                }
                times.Sort();
                Debug.Log("AstcEncodeCheck mixed: " + (compressed ? "ASTC cache" : "RGBA8 cache") + ", 8 tiles of " + (mixed ? "8 materials" : "1 material")
                    + ": median " + RunLog.Num(times[30]) + " ms, fastest " + RunLog.Num(times[0]) + ", slowest " + RunLog.Num(times[59]));
            }
            cache.Release();
        }
        probe.Release();
    }

    static int LevelOf(int tile, TexelCache cache, int material)
    {
        for (int i = 0; i < Picks.GetLength(0); i++)
            if (cache.TileNumber(0, Picks[i, 0], Picks[i, 1], Picks[i, 2]) == tile) return Picks[i, 0];
        return -1;
    }

    // Draws the texture into a 1x1 target and waits for it, so that all work queued before is done.
    static void Sync(Texture source, RenderTexture probe)
    {
        Graphics.Blit(source, probe);
        AsyncGPUReadback.Request(probe).WaitForCompletion();
    }

    // A rectangle of a texture as the sampler returns it (point sampling), RGBA8, rows in the order of the texture's rows.
    static byte[] Region(Texture source, RectInt rect)
    {
        var target = RenderTexture.GetTemporary(source.width, source.height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
        FilterMode old = source.filterMode;
        source.filterMode = FilterMode.Point;
        Graphics.Blit(source, target);
        source.filterMode = old;
        var picture = new Texture2D(rect.width, rect.height, TextureFormat.RGBA32, false, true);
        RenderTexture.active = target;
        picture.ReadPixels(new Rect(rect.x, rect.y, rect.width, rect.height), 0, 0);
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(target);
        byte[] bytes = picture.GetRawTextureData();
        Object.DestroyImmediate(picture);
        return bytes;
    }
}
