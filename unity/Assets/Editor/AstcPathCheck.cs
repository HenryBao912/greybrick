using System.Collections.Generic;
using Unity.Collections;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

// Stage 0 of the compressed texel cache: can ASTC blocks that a compute shader made become an ASTC texture that
// the hardware samples, and what does the way there cost? A compute shader cannot write into a compressed texture.
// Tried here, on this machine:
//   direct     Graphics.CopyTexture from an integer texture with one 128-bit texel per block into an ASTC texture
//   readback   the blocks are written into a buffer, read back, put into a small ASTC "staging" texture
//              (SetPixelData, Apply), and each tile is copied from there into its slot of the ASTC cache texture
//              (Graphics.CopyTexture with a region, ASTC to ASTC)
// The blocks are void-extent blocks (one colour each), so the result can be checked exactly.
// A tile is 68x68 texels (64 and a border of 2 on every side = 17x17 blocks) and has three maps side by side.
//   Unity -batchmode -projectPath unity -executeMethod AstcPathCheck.Run -quit
public static class AstcPathCheck
{
    const int TileBlocks = 17, Maps = 3, Tiles = 32;                 // one frame's budget of tiles
    const int BlocksPerRow = TileBlocks * Maps, BlockRows = TileBlocks * Tiles;
    const int SlotWidth = BlocksPerRow * 4, SlotHeight = TileBlocks * 4;
    const int SlotsPerRow = 12, SlotRows = 53;                       // 636 slots, the size of the present cache

    static readonly List<string> errors = new List<string>();

    [MenuItem("Demo/ASTC Path Check")]
    public static void Run()
    {
        var o = new List<string>();
        void Add(string key, object value) { o.Add("\"" + key + "\": \"" + value + "\""); }
        void Num(string key, double value, string format = "F4") { o.Add("\"" + key + "\": " + RunLog.Num(value, format)); }
        Application.logMessageReceived += OnLog;

        Add("device", SystemInfo.graphicsDeviceName);
        Add("unity", Application.unityVersion);
        Add("copy_texture_support", SystemInfo.copyTextureSupport);
        Add("astc_4x4_sample", SystemInfo.IsFormatSupported(GraphicsFormat.RGBA_ASTC4X4_UNorm, GraphicsFormatUsage.Sample));
        Add("astc_4x4_set_pixels", SystemInfo.IsFormatSupported(GraphicsFormat.RGBA_ASTC4X4_UNorm, GraphicsFormatUsage.SetPixels));
        Add("astc_4x4_render", SystemInfo.IsFormatSupported(GraphicsFormat.RGBA_ASTC4X4_UNorm, GraphicsFormatUsage.Render));
        Add("astc_4x4_loadstore", SystemInfo.IsFormatSupported(GraphicsFormat.RGBA_ASTC4X4_UNorm, GraphicsFormatUsage.LoadStore));
        Add("rgba32_uint_loadstore", SystemInfo.IsFormatSupported(GraphicsFormat.R32G32B32A32_UInt, GraphicsFormatUsage.LoadStore));
        Add("rgba32_uint_render", SystemInfo.IsFormatSupported(GraphicsFormat.R32G32B32A32_UInt, GraphicsFormatUsage.Render));

        var shader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Editor/AstcProbe.compute");
        int groupsX = (BlocksPerRow + 7) / 8, groupsY = (BlockRows + 7) / 8;
        shader.SetInt("BlocksPerRow", BlocksPerRow);

        // The cache texture: ASTC 4x4, linear, no mip chain, no copy on the CPU.
        long before = GpuMemory.Allocated();
        var cache = new Texture2D(SlotsPerRow * SlotWidth, SlotRows * SlotHeight, TextureFormat.ASTC_4x4, false, true);
        cache.filterMode = FilterMode.Bilinear;
        cache.wrapMode = TextureWrapMode.Clamp;
        cache.Apply(false, true);
        Num("cache_texture_bytes_computed", (double)cache.width * cache.height, "F0");      // 8 bits per texel
        Num("cache_texture_bytes_metal", GpuMemory.Allocated() - before, "F0");
        Add("cache_texture_size", cache.width + "x" + cache.height + ", " + SlotsPerRow * SlotRows + " slots of " + SlotWidth + "x" + SlotHeight);

        // ---- direct: an integer texture with one texel per block, copied into an ASTC texture ----
        bool integerTexture = SystemInfo.IsFormatSupported(GraphicsFormat.R32G32B32A32_UInt, GraphicsFormatUsage.LoadStore);
        if (integerTexture)
        {
            var blocks = new RenderTexture(BlocksPerRow, BlockRows, 0, GraphicsFormat.R32G32B32A32_UInt);
            blocks.enableRandomWrite = true;
            blocks.Create();
            int k = shader.FindKernel("WriteTexture");
            shader.SetTexture(k, "BlockTexture", blocks);
            shader.SetInt("Seed", 7);
            shader.Dispatch(k, groupsX, groupsY, 1);
            var whole = new Texture2D(BlocksPerRow * 4, BlockRows * 4, TextureFormat.ASTC_4x4, false, true);
            whole.Apply(false, true);
            Add("direct_whole_texture", Try(() => Graphics.CopyTexture(blocks, whole)));
            Add("direct_region", Try(() => Graphics.CopyTexture(blocks, 0, 0, 0, 0, BlocksPerRow, TileBlocks, cache, 0, 0, 0, 0)));
            // Block (5, 3) of the region would show the colour (5, 3, 7) on its 16 texels.
            Color32 landed = Colour(cache, 5 * 4 + 1, 3 * 4 + 1);
            Add("direct_region_result", landed.Equals(new Color32(5, 3, 7, 255)) ? "the copy arrived" : "nothing arrived: pixel " + landed);
            Add("direct_whole_result", Colour(whole, 2, 2).Equals(new Color32(0, 0, 7, 255)) ? "the copy arrived" : "nothing arrived: pixel " + Colour(whole, 2, 2));
            Object.DestroyImmediate(whole);

            // The direct way as a frame would use it: 32 tiles written, each copied into its slot. No readback.
            // Checked exactly on three rounds, and timed (each round waits for the GPU).
            var probe2 = new RenderTexture(1, 1, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
            var times = new List<double>();
            bool directExact = true;
            string directWrong = "";
            double copyOnly = 0;
            const int DirectRounds = 200;
            for (int r = 0; r < DirectRounds; r++)
            {
                var whole2 = System.Diagnostics.Stopwatch.StartNew();
                shader.SetInt("Seed", r);
                shader.Dispatch(k, groupsX, groupsY, 1);
                var c2 = System.Diagnostics.Stopwatch.StartNew();
                for (int t = 0; t < Tiles; t++)
                {
                    int slot = (r * Tiles + t) % (SlotsPerRow * SlotRows);
                    // Source region in blocks (texels of the integer texture), destination in texels of the ASTC texture.
                    Graphics.CopyTexture(blocks, 0, 0, 0, t * TileBlocks, BlocksPerRow, TileBlocks,
                                         cache, 0, 0, (slot % SlotsPerRow) * SlotWidth, (slot / SlotsPerRow) * SlotHeight);
                }
                copyOnly += c2.Elapsed.TotalMilliseconds;
                Graphics.Blit(cache, probe2);
                AsyncGPUReadback.Request(probe2).WaitForCompletion();
                times.Add(whole2.Elapsed.TotalMilliseconds);
                if (r == 0 || r == 1 || r == DirectRounds - 1)
                {
                    for (int t = 0; t < Tiles && directExact; t++)
                    {
                        int slot = (r * Tiles + t) % (SlotsPerRow * SlotRows);
                        int x0 = (slot % SlotsPerRow) * SlotWidth, y0 = (slot / SlotsPerRow) * SlotHeight;
                        Color32[] got = Region(cache, x0, y0, SlotWidth, SlotHeight);
                        for (int by = 0; by < TileBlocks && directExact; by++)
                            for (int bx = 0; bx < BlocksPerRow && directExact; bx++)
                            {
                                var want = new Color32((byte)bx, (byte)((t * TileBlocks + by) & 255), (byte)(r & 255), 255);
                                Color32 c = got[(by * 4 + 1) * SlotWidth + bx * 4 + 1];
                                if (!c.Equals(want)) { directExact = false; directWrong = "round " + r + " tile " + t + " block " + bx + "," + by + ": " + c + " not " + want; }
                            }
                    }
                }
            }
            times.Sort();
            Add("direct_path_exact", directExact ? "every block of 3 checked rounds arrived in its slot" : directWrong);
            Num("direct_round_ms_median", times[DirectRounds / 2]);
            Num("direct_round_ms_min", times[0]);
            Num("direct_round_ms_max", times[DirectRounds - 1]);
            Num("direct_mean_ms_32_region_copies", copyOnly / DirectRounds);
            probe2.Release();
            blocks.Release();
        }
        else Add("direct_whole_texture", "no integer texture with load and store on this machine");

        // ---- readback: buffer, read back, staging texture, region copy ----
        var buffer = new ComputeBuffer(BlocksPerRow * BlockRows, 16);
        var staging = new Texture2D(SlotWidth, BlockRows * 4, TextureFormat.ASTC_4x4, false, true);
        int kernel = shader.FindKernel("WriteBuffer");
        shader.SetBuffer(kernel, "Blocks", buffer);

        var clock = new System.Diagnostics.Stopwatch();
        const int Rounds = 200;
        double dispatchMs = 0, readbackMs = 0, uploadMs = 0, copyMs = 0, syncMs = 0;
        var roundMs = new List<double>();
        bool exact = true;
        string firstWrong = "";
        var probe = new RenderTexture(1, 1, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
        for (int r = 0; r < Rounds; r++)
        {
            var whole = System.Diagnostics.Stopwatch.StartNew();
            clock.Restart();
            shader.SetInt("Seed", r);
            shader.Dispatch(kernel, groupsX, groupsY, 1);
            AsyncGPUReadbackRequest request = AsyncGPUReadback.Request(buffer);
            dispatchMs += clock.Elapsed.TotalMilliseconds;

            clock.Restart();
            request.WaitForCompletion();
            NativeArray<byte> bytes = request.GetData<byte>();
            readbackMs += clock.Elapsed.TotalMilliseconds;

            clock.Restart();
            staging.SetPixelData(bytes, 0);
            staging.Apply(false, false);
            uploadMs += clock.Elapsed.TotalMilliseconds;

            clock.Restart();
            for (int t = 0; t < Tiles; t++)
            {
                int slot = (r * Tiles + t) % (SlotsPerRow * SlotRows);
                Graphics.CopyTexture(staging, 0, 0, 0, t * SlotHeight, SlotWidth, SlotHeight,
                                     cache, 0, 0, (slot % SlotsPerRow) * SlotWidth, (slot / SlotsPerRow) * SlotHeight);
            }
            copyMs += clock.Elapsed.TotalMilliseconds;

            // Wait until the GPU has done all of it, so that the round's time is the whole cost.
            clock.Restart();
            Graphics.Blit(cache, probe);
            AsyncGPUReadback.Request(probe).WaitForCompletion();
            syncMs += clock.Elapsed.TotalMilliseconds;
            roundMs.Add(whole.Elapsed.TotalMilliseconds);

            // Check three rounds exactly: every block of every tile, read from the cache texture through the sampler.
            if (r == 0 || r == 1 || r == Rounds - 1)
            {
                for (int t = 0; t < Tiles && exact; t++)
                {
                    int slot = (r * Tiles + t) % (SlotsPerRow * SlotRows);
                    int x0 = (slot % SlotsPerRow) * SlotWidth, y0 = (slot / SlotsPerRow) * SlotHeight;
                    Color32[] got = Region(cache, x0, y0, SlotWidth, SlotHeight);
                    for (int by = 0; by < TileBlocks && exact; by++)
                        for (int bx = 0; bx < BlocksPerRow && exact; bx++)
                        {
                            var want = new Color32((byte)bx, (byte)((t * TileBlocks + by) & 255), (byte)(r & 255), 255);
                            Color32 c = got[(by * 4 + 1) * SlotWidth + bx * 4 + 1];
                            if (!c.Equals(want)) { exact = false; firstWrong = "round " + r + " tile " + t + " block " + bx + "," + by + ": " + c + " not " + want; }
                        }
                }
            }
        }
        roundMs.Sort();
        Add("readback_path_exact", exact ? "every block of 3 checked rounds arrived in its slot" : firstWrong);
        Num("rounds", Rounds, "F0");
        Num("tiles_per_round", Tiles, "F0");
        Num("bytes_read_back_per_round", (double)buffer.count * 16, "F0");
        Num("round_ms_median", roundMs[Rounds / 2]);
        Num("round_ms_min", roundMs[0]);
        Num("round_ms_max", roundMs[Rounds - 1]);
        Num("mean_ms_dispatch_and_request", dispatchMs / Rounds);
        Num("mean_ms_wait_for_readback", readbackMs / Rounds);
        Num("mean_ms_set_pixel_data_and_apply", uploadMs / Rounds);
        Num("mean_ms_32_region_copies", copyMs / Rounds);
        Num("mean_ms_gpu_sync", syncMs / Rounds);
        Num("ms_per_tile_median", roundMs[Rounds / 2] / Tiles);

        Application.logMessageReceived -= OnLog;
        o.Add("\"errors_logged\": [" + string.Join(", ", errors.ConvertAll(e => "\"" + e.Replace("\\", "/").Replace("\"", "'") + "\"")) + "]");
        string id = RunLog.Append("astc_path_check",
            "\"what\": \"stage 0 of the compressed texel cache: ways to turn blocks made by a compute shader into an ASTC 4x4 texture; "
            + "void-extent blocks; a tile is 68x68 texels with three maps side by side (204x68); times are wall-clock in the editor, "
            + "each round waits for the readback and for the GPU, so they are an upper bound for a frame that does not wait\", "
            + string.Join(", ", o));
        buffer.Release();
        probe.Release();
        Object.DestroyImmediate(staging);
        Object.DestroyImmediate(cache);
        Debug.Log("AstcPathCheck logged as " + id);
    }

    static void OnLog(string message, string stack, LogType type)
    {
        if (type == LogType.Error || type == LogType.Exception || type == LogType.Assert) errors.Add(message.Split('\n')[0]);
    }

    // Runs one call and says what Unity said about it.
    static string Try(System.Action call)
    {
        int had = errors.Count;
        try { call(); }
        catch (System.Exception e) { return "exception: " + e.Message.Split('\n')[0].Replace("\"", "'"); }
        return errors.Count > had ? "error: " + errors[errors.Count - 1].Replace("\"", "'") : "no error reported";
    }

    // A region of a texture as the sampler returns it (point sampling), 8 bits per channel.
    static Color32[] Region(Texture source, int x, int y, int width, int height)
    {
        var target = RenderTexture.GetTemporary(source.width, source.height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
        FilterMode old = source.filterMode;
        source.filterMode = FilterMode.Point;
        Graphics.Blit(source, target);
        source.filterMode = old;
        var picture = new Texture2D(width, height, TextureFormat.RGBA32, false, true);
        RenderTexture.active = target;
        // ReadPixels counts rows from the bottom; texture rows of raw data count from the first row stored.
        picture.ReadPixels(new Rect(x, y, width, height), 0, 0);
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(target);
        Color32[] pixels = picture.GetPixels32();
        Object.DestroyImmediate(picture);
        return pixels;
    }

    static Color32 Colour(Texture source, int x, int y)
    {
        return Region(source, x, y, 1, 1)[0];
    }
}
