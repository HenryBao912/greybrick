using System.Collections.Generic;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// The picture of the shared texel cache against the full decode, in the second scene, without entering Play mode.
// For 1, 2, 4 and 8 materials, three cache sizes and three arrangements, 1920x1080 pictures, 8-bit RGB values.
// The reference is codec A decoded at load into ordinary textures with hardware trilinear filtering.
//   floor, walls   200 steps of the loop from an empty cache on the still view, then: the share of the surfaces'
//                  pixels on a coarser level, the picture against the reference, and what the loop still did in
//                  the last 64 steps (a view that wants more tiles than the cache holds never comes to rest)
//   walk           600 frames along the row of walls from an empty cache; every second frame is scored
// Feedback is used exactly one frame later, so a run is the same every time.
// Also, once per number of materials and arrangement: the ASTC picture against the reference, as a check that
// the ASTC maps are loaded the right way round (the two are different codecs, so they do not agree exactly).
//   Unity -batchmode -projectPath unity -executeMethod ManyCheck.Run -quit
public static class ManyCheck
{
    const int Width = 1920, Height = 1080;
    static ManyDemo demo;
    static Camera camera;
    static RenderTexture target;
    static Texture2D picture;

    [MenuItem("Demo/Many Materials Check")]
    public static void Run()
    {
        Check(false);
    }

    // The same with the compressed cache (ASTC 4x4 tiles). Its picture differs from the full decode also where
    // every tile is in the cache, because the tiles are compressed a second time.
    //   Unity -batchmode -projectPath unity -executeMethod ManyCheck.RunCompressed -quit
    [MenuItem("Demo/Many Materials Check, ASTC cache")]
    public static void RunCompressed()
    {
        Check(true);
    }

    static void Check(bool compressed)
    {
        EditorSceneManager.OpenScene(ManyBuild.ScenePath);
        demo = Object.FindFirstObjectByType<ManyDemo>();
        demo.Init();
        demo.compressedCache = compressed;
        camera = Camera.main;
        target = new RenderTexture(Width, Height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        picture = new Texture2D(Width, Height, TextureFormat.RGB24, false);
        camera.targetTexture = target;

        var rows = new List<string>();
        var astcRows = new List<string>();
        foreach (int n in ManyDemo.Counts)
        {
            demo.LoadFiles(n);
            demo.LoadAstc();
            demo.LoadDecoded();
            foreach (string a in ManyDemo.Arrangements)
            {
                demo.Arrange(a);
                ManyDemo.PlaceCamera(camera, a, a == "walk" ? ManyDemo.WalkFrames / 2 : 0);
                demo.Show("astc");
                byte[] astc = Render();
                demo.Show("decoded");
                byte[] reference = Render();
                astcRows.Add("{\"materials\": " + n + ", \"arrangement\": \"" + a + "\", \"psnr\": " + RunLog.Num(Psnr(astc, reference), "F2") + "}");
            }
            foreach (int capacity in ManyDemo.Capacities)
            {
                TexelCache cache = demo.NewCache(capacity);
                demo.cache = cache;
                foreach (string a in ManyDemo.Arrangements)
                {
                    demo.Arrange(a);
                    string head = "{\"materials\": " + n + ", \"capacity_tiles\": " + capacity + ", \"slots\": " + cache.Slots
                        + ", \"arrangement\": \"" + a + "\", ";
                    rows.Add(head + (a == "walk" ? Walk(cache) : Still(cache, a)) + "}");
                }
                cache.Release();
                demo.cache = null;
            }
            demo.Unload();
        }

        string id = RunLog.Append(compressed ? "many_materials_astc_cache_check" : "many_materials_check",
            "\"material_set\": \"" + ManyDemo.Root + "\", \"cache_is_astc\": " + (compressed ? "true" : "false") + ", "
            + "\"what\": \"the shared texel cache against codec A decoded at load (hardware trilinear), second scene, in the editor, "
            + "1920x1080 pictures, 8-bit RGB values; place p shows material p mod N; feedback used exactly one frame later; "
            + "psnr 999 = identical\", "
            + "\"device\": \"" + SystemInfo.graphicsDeviceName + "\", \"unity\": \"" + Application.unityVersion + "\", "
            + "\"budget_tiles_per_frame\": " + TexelCache.Budget + ", \"materials_in_order\": [\"" + string.Join("\", \"", ManyDemo.Names) + "\"], "
            + "\"astc_picture_against_decode_at_load\": [" + string.Join(", ", astcRows) + "], "
            + "\"rows\": [" + string.Join(", ", rows) + "]");
        camera.targetTexture = null;
        Debug.Log("ManyCheck logged as " + id);
    }

    // A look with the eye: eight materials, the largest cache, every arrangement, as PNG files in unity/Build/look/
    // (cache, decoded at load, ASTC, and the cache's pixels on a coarser level in red). Nothing is logged.
    //   Unity -batchmode -projectPath unity -executeMethod ManyCheck.Look -quit
    public static void Look()
    {
        EditorSceneManager.OpenScene(ManyBuild.ScenePath);
        demo = Object.FindFirstObjectByType<ManyDemo>();
        demo.Init();
        camera = Camera.main;
        target = new RenderTexture(Width, Height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        picture = new Texture2D(Width, Height, TextureFormat.RGB24, false);
        camera.targetTexture = target;
        System.IO.Directory.CreateDirectory("Build/look");
        long before = GpuMemory.Allocated();
        demo.LoadFiles(ManyDemo.Places);
        demo.LoadAstc();
        demo.LoadDecoded();
        TexelCache cache = demo.NewCache(ManyDemo.Capacities[ManyDemo.Capacities.Length - 1]);
        demo.cache = cache;
        foreach (string a in ManyDemo.Arrangements)
        {
            demo.Arrange(a);
            ManyDemo.PlaceCamera(camera, a, a == "walk" ? ManyDemo.WalkFrames / 2 : 0);
            demo.Show("cache");
            cache.Reset();
            for (int s = 0; s < 200; s++) demo.StepCache(camera, true);
            foreach (string m in new[] { "cache", "decoded", "astc" })
            {
                demo.Show(m);
                Render();
                System.IO.File.WriteAllBytes("Build/look/" + a + "_" + m + ".png", picture.EncodeToPNG());
            }
            demo.Show("cache");
            demo.SetView(5);
            Render();
            demo.SetView(0);
            System.IO.File.WriteAllBytes("Build/look/" + a + "_coarser.png", picture.EncodeToPNG());
            Debug.Log("ManyCheck look " + a + ": " + cache.Used + " of " + cache.Slots + " slots, wanted " + cache.wantedLast + ", waiting " + cache.waitingLast);
        }
        Debug.Log("ManyCheck look: Metal allocated before " + before + ", with everything loaded " + GpuMemory.Allocated());
        camera.targetTexture = null;
        demo.Unload();
    }

    // The current view as 8-bit RGB values.
    static byte[] Render()
    {
        camera.Render();
        RenderTexture.active = target;
        picture.ReadPixels(new Rect(0, 0, Width, Height), 0, 0);
        RenderTexture.active = null;
        return (byte[])picture.GetRawTextureData().Clone();
    }

    static double Psnr(byte[] a, byte[] b)
    {
        double squares = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; squares += d * d; }
        return squares == 0 ? 999.0 : 10.0 * System.Math.Log10(255.0 * 255.0 * a.Length / squares);
    }

    // The share of the surfaces' pixels where a coarser level stands in for a missing tile (view 5 of the wall shader).
    static double CoarserShare()
    {
        demo.Show("cache");
        demo.SetView(5);
        byte[] marks = Render();
        demo.SetView(0);
        long coarser = 0, fine = 0;
        for (int i = 0; i < marks.Length; i += 3)
        {
            if (marks[i] > 128) coarser++;
            else if (marks[i + 1] > 128) fine++;
        }
        return coarser + fine == 0 ? 0.0 : coarser / (double)(coarser + fine);
    }

    static string Still(TexelCache cache, string arrangement)
    {
        ManyDemo.PlaceCamera(camera, arrangement, 0);
        demo.Show("cache");
        cache.Reset();
        const int Steps = 200, Tail = 64;
        long decodedTail = 0, droppedTail = 0;
        int waitingMost = 0, wantedMost = 0;
        for (int s = 0; s < Steps; s++)
        {
            demo.StepCache(camera, true);
            if (s >= Steps - Tail)
            {
                decodedTail += cache.decodedLast;
                droppedTail += cache.evictedLast;
                if (cache.waitingLast > waitingMost) waitingMost = cache.waitingLast;
                if (cache.wantedLast > wantedMost) wantedMost = cache.wantedLast;
            }
        }
        double share = CoarserShare();
        demo.Show("cache");
        byte[] cached = Render();
        demo.Show("decoded");
        byte[] reference = Render();
        int maxAbs = 0;
        long differ = 0;
        for (int i = 0; i < cached.Length; i++)
        {
            int d = System.Math.Abs(cached[i] - reference[i]);
            if (d > maxAbs) maxAbs = d;
            if (d != 0) differ++;
        }
        return "\"steps\": " + Steps + ", \"share_on_a_coarser_level\": " + RunLog.Num(share, "F5")
            + ", \"psnr_against_decode_at_load\": " + RunLog.Num(Psnr(cached, reference), "F2")
            + ", \"values\": " + cached.Length + ", \"differ\": " + differ + ", \"max_abs\": " + maxAbs
            + ", \"slots_in_use\": " + cache.Used + ", \"most_tiles_wanted_in_one_frame\": " + wantedMost
            + ", \"last_64_steps\": {\"tiles_decoded\": " + decodedTail + ", \"tiles_dropped\": " + droppedTail
            + ", \"most_tiles_waiting\": " + waitingMost + "}";
    }

    static string Walk(TexelCache cache)
    {
        demo.Show("cache");
        cache.Reset();
        int frames = ManyDemo.WalkFrames, completeAt = -1, scored = 0, wantedMost = 0, waitingMost = 0;
        double shareSum = 0, shareMost = 0, lowest = 999, squares = 0;
        long values = 0;
        for (int f = 0; f < frames; f++)
        {
            ManyDemo.PlaceCamera(camera, "walk", f);
            demo.StepCache(camera, true);
            if (cache.wantedLast > wantedMost) wantedMost = cache.wantedLast;
            if (cache.waitingLast > waitingMost) waitingMost = cache.waitingLast;
            if (f % 2 == 1) continue;                               // every second frame is scored
            double share = CoarserShare();
            if (completeAt < 0 && share <= 0.001) completeAt = f;   // the cold start is over
            if (f < 30) continue;                                   // the first half second is the cold start
            demo.Show("cache");
            byte[] cached = Render();
            demo.Show("decoded");
            byte[] reference = Render();
            demo.Show("cache");
            double sum = 0;
            for (int i = 0; i < cached.Length; i++) { double d = cached[i] - reference[i]; sum += d * d; }
            double db = sum == 0 ? 999.0 : 10.0 * System.Math.Log10(255.0 * 255.0 * cached.Length / sum);
            if (db < lowest) lowest = db;
            squares += sum;
            values += cached.Length;
            shareSum += share;
            if (share > shareMost) shareMost = share;
            scored++;
        }
        double overall = squares == 0 ? 999.0 : 10.0 * System.Math.Log10(255.0 * 255.0 * values / squares);
        return "\"frames\": " + frames + ", \"frames_scored_after_frame_30\": " + scored
            + ", \"first_frame_with_under_0.1_percent_on_a_coarser_level\": " + completeAt
            + ", \"mean_share_on_a_coarser_level\": " + RunLog.Num(shareSum / scored, "F5")
            + ", \"largest_share_on_a_coarser_level\": " + RunLog.Num(shareMost, "F5")
            + ", \"lowest_psnr_against_decode_at_load\": " + RunLog.Num(lowest, "F2")
            + ", \"psnr_of_all_scored_frames_together\": " + RunLog.Num(overall, "F2")
            + ", \"most_tiles_wanted_in_one_frame\": " + wantedMost + ", \"most_tiles_waiting\": " + waitingMost
            + ", \"tiles_decoded_total\": " + cache.decodedTotal + ", \"tiles_dropped_total\": " + cache.evictedTotal;
    }
}
