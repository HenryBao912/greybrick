using System.Collections.Generic;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// Checks of the texel cache mode (mode 6), without entering Play mode. Logged in results/unity_runs.jsonl.
//   1. Complete cache: on views whose tiles all fit in the cache, the 1920x1080 picture of mode 6 against the
//      picture of codec A decoded at load (mode 4, hardware trilinear): how many 8-bit values differ, the largest
//      difference. Lit view on every camera position; on one position also colour, normal, roughness and AO.
//   2. Moving camera from an empty cache, feedback used exactly one frame later: per frame the share of the wall's
//      pixels that show a coarser level than they should, the PSNR of the picture against mode 4 on the same view
//      (999 = identical), tiles wanted, decoded, dropped and waiting.
//   Unity -batchmode -projectPath unity -executeMethod CacheCheck.Run -quit
public static class CacheCheck
{
    const int Width = 1920, Height = 1080;
    static Demo demo;
    static Camera camera;
    static RenderTexture target;
    static Texture2D picture;
    static TexelCache cache;
    static int cacheMode, loadMode;

    [MenuItem("Demo/Cache Check")]
    public static void Run()
    {
        Check("Codec A, texel cache", "texel_cache_check", "mode 6 (texel cache)", true);
    }

    // The same checks for mode 7, the cache with ASTC tiles. Its picture is not the one of mode 4, because the tiles
    // are compressed a second time, so here the differences are a measurement and not a pass or fail; only a
    // pixel on a coarser level in a complete view fails.
    //   Unity -batchmode -projectPath unity -executeMethod CacheCheck.RunCompressed -quit
    [MenuItem("Demo/Cache Check, ASTC cache")]
    public static void RunCompressed()
    {
        Check("Codec A, texel cache, ASTC", "texel_cache_astc_check", "mode 7 (texel cache with ASTC 4x4 tiles)", false);
    }

    // The two checks with the v2 file of the wall (scripts/unity_export.py v2).
    //   Unity -batchmode -projectPath unity -executeMethod CacheCheck.RunV2 -quit
    //   Unity -batchmode -projectPath unity -executeMethod CacheCheck.RunCompressedV2 -quit
    [MenuItem("Demo/Cache Check, v2")]
    public static void RunV2()
    {
        Demo.Codec = "hutong_wall_v2";
        Check("Codec A, texel cache", "texel_cache_check_v2", "mode 6 (texel cache) with the v2 file", true);
    }

    [MenuItem("Demo/Cache Check, ASTC cache, v2")]
    public static void RunCompressedV2()
    {
        Demo.Codec = "hutong_wall_v2";
        Check("Codec A, texel cache, ASTC", "texel_cache_astc_check_v2", "mode 7 (texel cache with ASTC 4x4 tiles) with the v2 file", false);
    }

    // The two checks with the v3c file of the wall (scripts/unity_export.py v3c).
    //   Unity -batchmode -projectPath unity -executeMethod CacheCheck.RunV3c -quit
    //   Unity -batchmode -projectPath unity -executeMethod CacheCheck.RunCompressedV3c -quit
    [MenuItem("Demo/Cache Check, v3c")]
    public static void RunV3c()
    {
        Demo.Codec = "hutong_wall_v3c";
        Check("Codec A, texel cache", "texel_cache_check_v3c", "mode 6 (texel cache) with the v3c file", true);
    }

    [MenuItem("Demo/Cache Check, ASTC cache, v3c")]
    public static void RunCompressedV3c()
    {
        Demo.Codec = "hutong_wall_v3c";
        Check("Codec A, texel cache, ASTC", "texel_cache_astc_check_v3c", "mode 7 (texel cache with ASTC 4x4 tiles) with the v3c file", false);
    }

    static void Check(string modeName, string recordName, string what, bool exact)
    {
        EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
        demo = Object.FindFirstObjectByType<Demo>();
        demo.Load();
        camera = Camera.main;
        target = new RenderTexture(Width, Height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        picture = new Texture2D(Width, Height, TextureFormat.RGB24, false);
        camera.targetTexture = target;
        for (int i = 0; i < demo.sets.Count; i++)
        {
            if (demo.sets[i].name == modeName) cacheMode = i;
            if (demo.sets[i].name == "Codec A") loadMode = i;
        }
        cache = demo.sets[cacheMode].cache;
        bool ok = true;

        // 1. Complete cache against decode at load.
        // wall: the whole wall, between levels 1 and 2. corner: a corner of the wall, between levels 0 and 1.
        // full: the wall fills the screen, level 0. close: single texels are large, level 0 magnified.
        var positions = new[] { new Vector3(0f, 0f, -2.6f), new Vector3(0.9f, 0.9f, -1.3f), new Vector3(0f, 0f, -0.9f), new Vector3(0.2f, 0.1f, -0.12f) };
        var names = new[] { "wall", "corner", "full", "close" };
        var viewNames = new[] { "lit", "colour", "normal", "roughness", "AO" };
        var complete = new List<string>();
        for (int p = 0; p < positions.Length; p++)
        {
            camera.transform.position = positions[p];
            int steps = Fill();
            long coarser, wallPixels;
            CountCoarser(out coarser, out wallPixels);
            int views = names[p] == "corner" ? viewNames.Length : 1;      // all five views on the view between two levels
            for (int v = 0; v < views; v++)
            {
                demo.SetView(v);
                demo.Show(cacheMode);
                byte[] cached = Render();
                demo.Show(loadMode);
                byte[] loaded = Render();
                int maxAbs = 0;
                long differ = 0;
                double squares = 0;
                for (int i = 0; i < cached.Length; i++)
                {
                    int d = System.Math.Abs(cached[i] - loaded[i]);
                    if (d > maxAbs) maxAbs = d;
                    if (d != 0) differ++;
                    squares += (double)d * d;
                }
                if ((exact && maxAbs > 2) || coarser > 0) ok = false;
                double db = squares == 0 ? 999.0 : 10.0 * System.Math.Log10(255.0 * 255.0 * cached.Length / squares);
                complete.Add("{\"view\": \"" + names[p] + "\", \"shown\": \"" + viewNames[v] + "\", \"values\": " + cached.Length
                    + ", \"differ\": " + differ + ", \"max_abs\": " + maxAbs + ", \"psnr\": " + RunLog.Num(db, "F2") + ", \"wall_pixels\": " + wallPixels
                    + ", \"pixels_on_a_coarser_level\": " + coarser + ", \"steps_to_fill\": " + steps
                    + ", \"slots_in_use\": " + cache.Used + "}");
            }
            demo.SetView(0);
        }

        // 2. Moving camera from an empty cache.
        var paths = new List<string>();
        paths.Add(Path("pan", 600, 30, f => Demo.PathPosition(f),
            "Demo.PathPosition: 0.6 m from the wall (level 0, magnified), over the whole wall, at most about 7 texels per frame"));
        paths.Add(Path("zoom", 120, 30, f => new Vector3(0f, 0f, Mathf.Lerp(-2.6f, -0.9f, f / 119f)),
            "straight towards the wall, from 2.6 m (levels 1 and 2) to 0.9 m (level 0); in between the whole wall is in view between levels 0 and 1, which is more tiles than the cache holds"));

        string id = RunLog.Append(recordName,
            "\"codec_file\": \"" + Demo.Codec + "\", \"what\": \"" + what + " in the editor, 1920x1080 pictures, 8-bit RGB values, against codec A decoded at load; psnr 999 = identical\", "
            + "\"cache_is_astc\": " + (cache.compressed ? "true" : "false") + ", "
            + "\"device\": \"" + SystemInfo.graphicsDeviceName + "\", \"unity\": \"" + Application.unityVersion + "\", "
            + "\"cache\": {\"tile\": " + TexelCache.Tile + ", \"capacity_tiles\": " + cache.capacity + ", \"always_present_tiles\": 7"
            + ", \"budget_tiles_per_frame\": " + TexelCache.Budget + ", \"cache_texture\": [" + cache.CacheWidth + ", " + cache.CacheHeight + "]"
            + ", \"cache_bytes\": " + cache.CacheBytes + ", \"latent_and_weight_bytes\": " + cache.LatentBytes + ", \"page_table_bytes\": " + cache.PageBytes
            + ", \"feedback_picture_bytes\": " + cache.FeedbackBytes(Width, Height) + ", \"gpu_bytes\": " + cache.GpuBytes(Width, Height) + "}, "
            + "\"complete_cache_against_decode_at_load\": [" + string.Join(", ", complete) + "], "
            + "\"moving\": [" + string.Join(", ", paths) + "]");
        camera.targetTexture = null;
        foreach (MaterialSet set in demo.sets)
        {
            if (set.cells != null) set.cells.Release();
            if (set.weights != null) set.weights.Release();
            if (set.cache != null) set.cache.Release();
        }
        Debug.Log("CacheCheck logged as " + id + (ok ? "" : " (FAILED: a complete view differs by more than 2 or shows a coarser level)"));
        if (!ok) throw new System.Exception("CacheCheck failed, see " + id);
    }

    // Runs the loop on the current view from an empty cache until 70 steps in a row decode nothing and nothing
    // waits (the feedback shifts through 64 positions, so every screen pixel has been asked). Returns the steps used.
    static int Fill()
    {
        demo.Show(cacheMode);
        cache.Reset();
        int quiet = 0, steps = 0;
        while (quiet < 70 && steps < 600)
        {
            demo.StepCache(camera, true);
            steps++;
            quiet = (cache.decodedLast == 0 && cache.waitingLast == 0) ? quiet + 1 : 0;
        }
        return steps - 70;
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

    // Counts the wall's pixels and those where a coarser level stands in for a missing tile (view 5 of the wall shader).
    static void CountCoarser(out long coarser, out long wallPixels)
    {
        demo.Show(cacheMode);
        demo.SetView(5);
        byte[] marks = Render();
        demo.SetView(0);
        coarser = 0;
        long fine = 0;
        for (int i = 0; i < marks.Length; i += 3)
        {
            if (marks[i] > 128) coarser++;
            else if (marks[i + 1] > 128) fine++;
        }
        wallPixels = coarser + fine;
    }

    // One camera path from an empty cache: `frames` frames of the move, then `hold` frames at its last position.
    static string Path(string name, int frames, int hold, System.Func<int, Vector3> position, string what)
    {
        demo.Show(cacheMode);
        cache.Reset();
        var share = new List<string>();
        var decoded = new List<string>();
        var evicted = new List<string>();
        var waiting = new List<string>();
        var wanted = new List<string>();
        var psnr = new List<string>();
        int completeAt = -1, total = frames + hold;
        double worstAfter = 0, worstMoving = 0, sumMoving = 0, lowestPsnr = 999, lowestPsnrMoving = 999;
        long decodedMoving = 0;
        int maxDecoded = 0, maxWanted = 0;
        for (int f = 0; f < total; f++)
        {
            camera.transform.position = position(Mathf.Min(f, frames - 1));
            demo.StepCache(camera, true);
            long coarser, wallPixels;
            CountCoarser(out coarser, out wallPixels);
            double s = wallPixels == 0 ? 0.0 : coarser / (double)wallPixels;
            // The lit picture of this frame against decode at load on the same view: PSNR over the 8-bit RGB values.
            demo.Show(cacheMode);
            byte[] now = Render();
            demo.Show(loadMode);
            byte[] reference = Render();
            demo.Show(cacheMode);
            double squares = 0;
            for (int i = 0; i < now.Length; i++) { double d = now[i] - reference[i]; squares += d * d; }
            double db = squares == 0 ? 999.0 : 10.0 * System.Math.Log10(255.0 * 255.0 * now.Length / squares);
            psnr.Add(RunLog.Num(db, "F2"));
            wanted.Add(cache.wantedLast.ToString());
            if (cache.wantedLast > maxWanted) maxWanted = cache.wantedLast;
            if (completeAt >= 0 && db < lowestPsnr) lowestPsnr = db;
            share.Add(RunLog.Num(s, "F5"));
            decoded.Add(cache.decodedLast.ToString());
            evicted.Add(cache.evictedLast.ToString());
            waiting.Add(cache.waitingLast.ToString());
            if (completeAt < 0 && s <= 0.001) completeAt = f;       // the cold start is over
            else if (completeAt >= 0 && f < frames)
            {
                if (s > worstAfter) worstAfter = s;
            }
            if (f >= frames / 2 && f < frames)                      // the second half of the move
            {
                if (s > worstMoving) worstMoving = s;
                if (db < lowestPsnrMoving) lowestPsnrMoving = db;
                sumMoving += s;
                decodedMoving += cache.decodedLast;
                if (cache.decodedLast > maxDecoded) maxDecoded = cache.decodedLast;
            }
        }
        // The last frame, camera still: the picture against decode at load on the same view.
        demo.Show(cacheMode);
        byte[] cached = Render();
        demo.Show(loadMode);
        byte[] loaded = Render();
        int maxAbs = 0;
        long differ = 0;
        for (int i = 0; i < cached.Length; i++)
        {
            int d = System.Math.Abs(cached[i] - loaded[i]);
            if (d > maxAbs) maxAbs = d;
            if (d != 0) differ++;
        }
        int half = frames - frames / 2;
        return "{\"path\": \"" + name + "\", \"what\": \"" + what + "\", \"frames_of_move\": " + frames + ", \"frames_of_hold\": " + hold
            + ", \"feedback\": \"used exactly one frame later\""
            + ", \"cold_start_complete_at_frame\": " + completeAt
            + ", \"largest_share_on_a_coarser_level_after_the_cold_start_while_moving\": " + RunLog.Num(worstAfter, "F5")
            + ", \"second_half_of_the_move\": {\"largest_share_on_a_coarser_level\": " + RunLog.Num(worstMoving, "F5")
            + ", \"mean_share_on_a_coarser_level\": " + RunLog.Num(sumMoving / half, "F5")
            + ", \"lowest_psnr_against_decode_at_load\": " + RunLog.Num(lowestPsnrMoving, "F2")
            + ", \"tiles_decoded_per_frame_mean\": " + RunLog.Num(decodedMoving / (double)half, "F2") + ", \"tiles_decoded_per_frame_most\": " + maxDecoded + "}"
            + ", \"lowest_psnr_against_decode_at_load_after_the_cold_start\": " + RunLog.Num(lowestPsnr, "F2")
            + ", \"most_tiles_wanted_in_one_frame\": " + maxWanted
            + ", \"tiles_decoded_total\": " + cache.decodedTotal + ", \"tiles_dropped_total\": " + cache.evictedTotal
            + ", \"last_frame_against_decode_at_load\": {\"values\": " + cached.Length + ", \"differ\": " + differ + ", \"max_abs\": " + maxAbs + "}"
            + ", \"share_on_a_coarser_level\": [" + string.Join(", ", share) + "]"
            + ", \"tiles_decoded\": [" + string.Join(", ", decoded) + "]"
            + ", \"tiles_dropped\": [" + string.Join(", ", evicted) + "]"
            + ", \"tiles_waiting\": [" + string.Join(", ", waiting) + "]"
            + ", \"tiles_wanted\": [" + string.Join(", ", wanted) + "]"
            + ", \"psnr_against_decode_at_load\": [" + string.Join(", ", psnr) + "]}";
    }
}
