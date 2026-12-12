using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

// The demo scene: one wall, six versions of its material, labels with their sizes.
// Keys: 1 to 6 choose the version, V changes the view (lit, colour, normal, roughness, AO),
// F switches vsync, arrows or WASD move the camera, Q and E zoom.
public class Demo : MonoBehaviour
{
    public ComputeShader decodeShader;   // Assets/Shaders/CodecDecode.compute
    public Shader wallShader;            // Assets/Shaders/Wall.shader
    public ComputeShader cacheShader;    // Assets/Shaders/TexelCache.compute
    public Shader feedbackShader;        // Assets/Shaders/CacheFeedback.shader

    // The level-0 scores written by the quality check (Assets/Editor/QualityCheck.cs).
    [System.Serializable] public class Quality { public string run_id; public double[] psnr_level0; }

    static readonly string[] ViewNames = { "lit", "colour", "normal", "roughness", "AO" };
    public static readonly Vector3 StartPosition = new Vector3(-1.3f, 0f, -2.6f);   // puts the wall right of the labels

    public List<MaterialSet> sets;
    string folder;
    Material material;
    int current, view;
    MaterialSet shown;                   // the version on the wall now
    Quality quality;
    public static string Codec = "hutong_wall";   // the folder of the codec A file, in StreamingAssets
    string codecFolder;
    bool showLabels = true;
    double frameMs;                      // wall-clock time per frame, smoothed, for the label
    float uvScale = 1f;                  // repeats of the texture across the wall
    int pathFrame = -1;                  // timing run only: the frame of the camera path, or -1 for no path
    long feedbackImages;                 // texel cache: feedback pictures used so far

    void Start()
    {
        Application.runInBackground = true;   // keep drawing when another window has the focus (a meeting app)
        Load();
        Show(3);                         // start on codec A, decoded at load
        if (RunLog.HasFlag("-timing") || RunLog.Argument("-shots") != null) StartCoroutine(TimingRun());
    }

    // Loads the six versions (this is where codec A is decoded) and builds the wall.
    public void Load()
    {
        folder = Path.Combine(Application.streamingAssetsPath, "hutong_wall");
        // The codec A file of the wall. "hutong_wall" is the first recipe; "hutong_wall_v2" the second (v2);
        // "hutong_wall_v3c" is v3c (v2 with finer grids for the small mip levels).
        // A built player takes it from the command line (-codec hutong_wall_v2), a check from the field Codec.
        string given = RunLog.Argument("-codec");
        if (given != null) Codec = given;
        codecFolder = Path.Combine(Application.streamingAssetsPath, Codec);
        sets = MaterialSets.LoadAll(folder, decodeShader, cacheShader, feedbackShader, codecFolder);
        material = new Material(wallShader);
        GetComponent<MeshFilter>().sharedMesh = WallMesh();
        GetComponent<MeshRenderer>().sharedMaterial = material;
        string scores = Path.Combine(codecFolder, "quality.json");
        if (File.Exists(scores)) quality = JsonUtility.FromJson<Quality>(File.ReadAllText(scores));
    }

    // Puts one version on the wall. Nothing else changes between modes.
    public void Show(int index)
    {
        current = index;
        Show(sets[index]);
    }

    void Show(MaterialSet set)
    {
        shown = set;
        material.DisableKeyword("PER_PIXEL_DECODE");
        material.DisableKeyword("TEXEL_CACHE");
        material.DisableKeyword("TEXEL_CACHE_ASTC");
        if (set.perPixel)
        {
            // No textures: the shader gets the latents and weights and decodes in every pixel.
            material.EnableKeyword("PER_PIXEL_DECODE");
            material.SetBuffer("Cells", set.cells);
            material.SetBuffer("Weights", set.weights);
            CodecDecoder.Bind(material, set.file);
        }
        else if (set.cache != null)
        {
            // No decoded texture: the shader reads the page table and the cache texture.
            material.EnableKeyword(set.cache.Keyword);
            set.cache.Bind(material);
        }
        else
        {
            material.SetTexture("_ColorMap", set.color);
            material.SetTexture("_NormalMap", set.normal);
            material.SetTexture("_MaskMap", set.mask);
            material.SetFloat("_NormalInRA", set.normalInRA ? 1f : 0f);
        }
    }

    // The texel cache's work for one frame: decode what earlier frames asked for, then ask for this frame.
    // Nothing happens in the other modes. wait: see TexelCache.Step.
    public void StepCache(Camera camera, bool wait)
    {
        if (shown == null || shown.cache == null) return;
        shown.cache.Step(camera, GetComponent<MeshFilter>().sharedMesh, transform.localToWorldMatrix, uvScale, wait);
    }

    // For the checks: the view (0 to 4 as the V key, 5 = texel cache pixels on a coarser level) and the repeats.
    public void SetView(int index) { material.SetFloat("_View", index); }
    public void SetUvScale(float scale) { uvScale = scale; material.SetFloat("_UvScale", scale); }

    // The camera path of the timing run and of the cache check: the camera stays 0.6 m from the wall, where the
    // wall fills the screen and one texel is wider than one pixel, and wanders over the whole wall.
    // At most about 7 texels per frame. The cache holds 628 of the 1,024 level-0 tiles, so tiles come and go.
    public static Vector3 PathPosition(int frame)
    {
        return new Vector3(0.38f * Mathf.Sin(0.012f * frame), 0.65f * Mathf.Sin(0.0085f * frame), -0.6f);
    }

    // A 2 m x 2 m quad facing the camera. Row 0 of every texture is the top of the image,
    // so the top vertices get v = 0.
    static Mesh WallMesh()
    {
        var mesh = new Mesh();
        mesh.vertices = new[] { new Vector3(-1, -1, 0), new Vector3(1, -1, 0), new Vector3(-1, 1, 0), new Vector3(1, 1, 0) };
        mesh.uv = new[] { new Vector2(0, 1), new Vector2(1, 1), new Vector2(0, 0), new Vector2(1, 0) };
        mesh.normals = new[] { Vector3.back, Vector3.back, Vector3.back, Vector3.back };
        // Tangent = +u = world right. w = -1 makes the bitangent point up, towards the top of the image,
        // which is what an OpenGL-convention normal map expects.
        var tangent = new Vector4(1, 0, 0, -1);
        mesh.tangents = new[] { tangent, tangent, tangent, tangent };
        mesh.triangles = new[] { 0, 2, 1, 2, 3, 1 };
        return mesh;
    }

    void Update()
    {
        for (int i = 0; i < sets.Count; i++)
            if (Input.GetKeyDown(KeyCode.Alpha1 + i)) Show(i);
        if (Input.GetKeyDown(KeyCode.V))
        {
            view = (view + 1) % ViewNames.Length;
            material.SetFloat("_View", view);
        }
        // Vsync off: frames are drawn as fast as possible, so the frame time shows the real cost.
        if (Input.GetKeyDown(KeyCode.F)) QualitySettings.vSyncCount = QualitySettings.vSyncCount == 0 ? 1 : 0;

        // Camera: move in the wall's plane, zoom along z. Steps shrink when close to the wall.
        Transform cam = Camera.main.transform;
        Vector3 p = cam.position;
        float distance = -p.z;
        p.x += Input.GetAxisRaw("Horizontal") * distance * Time.unscaledDeltaTime;
        p.y += Input.GetAxisRaw("Vertical") * distance * Time.unscaledDeltaTime;
        if (Input.GetKey(KeyCode.E)) distance *= 1f - Time.unscaledDeltaTime;
        if (Input.GetKey(KeyCode.Q)) distance *= 1f + Time.unscaledDeltaTime;
        p.z = -Mathf.Clamp(distance, 0.05f, 6f);
        cam.position = p;
        if (pathFrame >= 0) cam.position = PathPosition(pathFrame++);

        // The texel cache works before the picture is drawn. Feedback is used when the GPU hands it over.
        StepCache(Camera.main, false);
        if (shown != null && shown.cache != null) feedbackImages += shown.cache.feedbackImagesLast;

        // Time since the last frame, smoothed so the label can be read.
        frameMs += (Time.unscaledDeltaTime * 1000.0 - frameMs) * 0.05;
    }

    static string Megabytes(long bytes) { return (bytes / 1e6).ToString("F2") + " MB"; }   // 1 MB = 10^6 bytes

    void OnGUI()
    {
        if (!showLabels || sets == null) return;
        // Draw as if the screen were 1080 pixels high, so the text has the same size on any display.
        float scale = Screen.height / 1080f;
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));
        var text = new GUIStyle(GUI.skin.label) { fontSize = 18, richText = true, wordWrap = true };
        double texels = (double)sets[0].size * sets[0].size;

        GUILayout.BeginArea(new Rect(12, 12, 1010, 650), GUI.skin.box);
        Row(text, "<b>key  mode</b>", "<b>file, full mip chain</b>", "<b>level-0 PSNR</b>", "<b>GPU memory this mode needs</b>");
        for (int i = 0; i < sets.Count; i++)
        {
            MaterialSet set = sets[i];
            string size = (set.fileBytes * 8.0 / texels).ToString("F2") + " bpp,  " + Megabytes(set.fileBytes);
            string score = "not measured";
            if (i == 0) score = "reference";
            else if (set.cache != null && set.cache.compressed) score = "under mode 4";   // compressed a second time
            else if (set.perPixel || set.cache != null) score = "as mode 4";   // the same decoder and the same texels
            else if (quality != null && i < quality.psnr_level0.Length) score = quality.psnr_level0[i].ToString("F2") + " dB";
            if (set.cache != null) set.gpuBytes = set.cache.GpuBytes(Screen.width, Screen.height);
            string gpu = Megabytes(set.gpuBytes) + "  (" + set.gpuNote + ")";
            GUI.contentColor = i == current ? Color.yellow : Color.white;
            Row(text, (i + 1) + "    " + set.name, size, score, gpu);
        }
        GUI.contentColor = Color.white;
        GUILayout.Space(6);
        GUILayout.Label("Mode 4: codec A was decoded once at load by a compute shader, all 12 mip levels, in "
            + sets[3].decodeMs.ToString("F0") + " ms.", text);
        GUILayout.Label("<color=#ffb060>Decode at load saves download and file size, not runtime memory: "
            + "the GPU then holds a full uncompressed texture.</color>", text);
        GUILayout.Label("<color=#ffb060>Mode 5 keeps only the latents on the GPU, but runs the decoder up to 8 times per pixel "
            + "in every frame.</color>", text);
        TexelCache cache = null, compressedCache = null;
        foreach (MaterialSet s in sets)
            if (s.cache != null) { if (s.cache.compressed) compressedCache = s.cache; else cache = s.cache; }
        if (cache != null)
        {
            GUILayout.Label("Mode 6: the texel cache. A texel is decoded once, when it comes into view, into a cache texture of fixed size ("
                + Megabytes(cache.CacheBytes) + "). The hardware filters that texture. No decoder runs per pixel and no TAA is needed.", text);
            GUILayout.Label("<color=#ffb060>This demo has one material, so mode 6 needs more GPU memory than ASTC (modes 2 and 3). "
                + "The cache has the same size for any number of materials: the saving starts only when many are loaded, "
                + "and this demo cannot show that.</color>", text);
            if (compressedCache != null)
                GUILayout.Label("Mode 7: the same cache with its tiles stored as ASTC 4x4 (" + Megabytes(compressedCache.CacheBytes)
                    + "). The tiles are compressed a second time, so the picture is no longer exactly the one of mode 4.", text);
            if (sets[current].cache != null)
            {
                TexelCache shownCache = sets[current].cache;
                GUILayout.Label("cache: " + shownCache.Used + " of " + shownCache.Slots + " slots in use, "
                    + shownCache.decodedLast + " tiles decoded this frame, " + shownCache.waitingLast + " waiting", text);
            }
        }
        GUILayout.Label("view: " + ViewNames[view] + "      frame: " + frameMs.ToString("F2") + " ms, vsync "
            + (QualitySettings.vSyncCount == 0 ? "off" : "on") + ", labels included"
            + (quality != null ? "      PSNR from run " + quality.run_id : ""), text);
        GUILayout.Label("keys: 1 to " + sets.Count + " mode, V view, F vsync, arrows move, Q and E zoom      (all modes stay loaded, so switching is instant)", text);
        GUILayout.EndArea();
    }

    static void Row(GUIStyle text, string a, string b, string c, string d)
    {
        GUILayout.BeginHorizontal();
        GUILayout.Label(a, text, GUILayout.Width(240));
        GUILayout.Label(b, text, GUILayout.Width(270));
        GUILayout.Label(c, text, GUILayout.Width(150));
        GUILayout.Label(d, text, GUILayout.Width(320));
        GUILayout.EndHorizontal();
    }

    // Started from the command line of a built player; quits when done.
    //   -shots FOLDER   save a screenshot of every mode, with the labels
    //   -timing         measure frame times and the decode at load, and log one run
    IEnumerator TimingRun()
    {
        QualitySettings.vSyncCount = 0;                 // do not wait for the display
        Application.targetFrameRate = -1;               // as many frames as possible
        Screen.SetResolution(1920, 1080, false);
        for (int i = 0; i < 30; i++) yield return null;

        string shots = RunLog.Argument("-shots");
        if (shots != null)
        {
            for (int s = 0; s < sets.Count; s++)
            {
                Show(s);
                for (int i = 0; i < (sets[s].cache != null ? 150 : 30); i++) yield return null;   // the cache needs frames to fill
                ScreenCapture.CaptureScreenshot(Path.Combine(shots, "mode_" + (s + 1) + ".png"));
                for (int i = 0; i < 5; i++) yield return null;
            }
        }

        if (!RunLog.HasFlag("-timing")) { Application.Quit(); yield break; }

        // Frame time of every mode on the same view: the wall fills the whole screen, no labels.
        // Measured as wall-clock time per frame: seconds until the GPU has finished N frames / N.
        // Waiting for the GPU matters: with vsync off the CPU can queue frames faster than the GPU draws them.
        // Rows:
        //   every mode with the camera still, 0.9 m from the wall
        //   the per-pixel mode with the texture repeated 1.4 times, which puts every pixel between two mip levels
        //   (8 decodes per pixel instead of 4)
        //   every mode but the per-pixel one with the camera on the path of PathPosition: the texel cache then
        //   decodes and drops tiles all the time, and the other modes are timed on the same frames
        // Every row is timed the same way: frames follow each other with no pause, so the GPU is busy in every row.
        showLabels = false;
        var still = new Vector3(0f, 0f, -0.9f);
        var names = new List<string>();
        var scales = new List<float>();
        var which = new List<MaterialSet>();
        var moving = new List<bool>();
        foreach (MaterialSet set in sets) { names.Add(set.name); scales.Add(1f); which.Add(set); moving.Add(false); }
        foreach (MaterialSet set in sets)
            if (set.perPixel) { names.Add(set.name + ", between two mip levels"); scales.Add(1.4f); which.Add(set); moving.Add(false); }
        foreach (MaterialSet set in sets)
            if (!set.perPixel) { names.Add(set.name + ", moving camera"); scales.Add(1f); which.Add(set); moving.Add(true); }

        var sync = new RenderTexture(1, 1, 0, RenderTextureFormat.ARGB32);
        sync.Create();

        // Several rounds over all rows, so that a slow moment of the machine does not land on one mode only.
        const int Rounds = 5;
        var wall = new List<double>[which.Count];
        var decodedPerFrame = new List<double>[which.Count];      // texel cache rows only
        var evictedPerFrame = new List<double>[which.Count];
        var feedbackPerFrame = new List<double>[which.Count];
        for (int r = 0; r < which.Count; r++)
        {
            wall[r] = new List<double>();
            decodedPerFrame[r] = new List<double>();
            evictedPerFrame[r] = new List<double>();
            feedbackPerFrame[r] = new List<double>();
        }
        for (int round = 0; round < Rounds; round++)
        {
            for (int r = 0; r < which.Count; r++)
            {
                Show(which[r]);
                SetUvScale(scales[r]);
                Camera.main.transform.position = still;
                pathFrame = moving[r] ? 0 : -1;                               // every moving row sees the same path from its start
                int settle = which[r].perPixel ? 10 : 200;                    // frames to let the frame time settle
                int window = which[r].perPixel ? 30 : 600;                    // frames measured (per-pixel frames are slow)
                for (int i = 0; i < settle; i++) yield return null;
                WaitForGpu(sync);                                             // start with an empty queue
                TexelCache cache = which[r].cache;
                long decodedBefore = cache != null ? cache.decodedTotal : 0, evictedBefore = cache != null ? cache.evictedTotal : 0;
                long feedbackBefore = feedbackImages;
                double start = Time.realtimeSinceStartupAsDouble;
                for (int i = 0; i < window; i++) yield return null;
                WaitForGpu(sync);                                             // a frame counts once the GPU has drawn it
                wall[r].Add((Time.realtimeSinceStartupAsDouble - start) * 1000.0 / window);
                if (cache != null)
                {
                    decodedPerFrame[r].Add((cache.decodedTotal - decodedBefore) / (double)window);
                    evictedPerFrame[r].Add((cache.evictedTotal - evictedBefore) / (double)window);
                    feedbackPerFrame[r].Add((feedbackImages - feedbackBefore) / (double)window);
                }
                pathFrame = -1;
            }
        }
        SetUvScale(1f);
        Camera.main.transform.position = still;
        var frameRows = new List<string>();
        for (int r = 0; r < which.Count; r++)
        {
            var rounds = new List<string>();
            foreach (double w in wall[r]) rounds.Add(RunLog.Num(w));
            wall[r].Sort();
            string row = "{\"mode\": \"" + names[r] + "\", \"ms_per_frame_median\": " + RunLog.Num(wall[r][Rounds / 2])
                + ", \"ms_per_frame_min\": " + RunLog.Num(wall[r][0]) + ", \"ms_per_frame_max\": " + RunLog.Num(wall[r][Rounds - 1])
                + ", \"ms_per_frame_rounds\": [" + string.Join(", ", rounds) + "]";
            if (which[r].cache != null)
                row += ", \"tiles_decoded_per_frame_rounds\": [" + Join(decodedPerFrame[r]) + "], \"tiles_evicted_per_frame_rounds\": ["
                    + Join(evictedPerFrame[r]) + "], \"feedback_pictures_used_per_frame_rounds\": [" + Join(feedbackPerFrame[r]) + "]";
            frameRows.Add(row + "}");
        }

        // Decode at load. The first decode (done in Load) can include compiling the shader for the GPU;
        // five more show the time once that is done.
        Show(3);
        for (int i = 0; i < 10; i++) yield return null;
        WaitForGpu(sync);
        var clock = System.Diagnostics.Stopwatch.StartNew();
        CodecFile file = CodecFile.Load(folder);
        double readMs = clock.Elapsed.TotalMilliseconds;
        var repeats = new List<string>();
        for (int i = 0; i < 5; i++)
        {
            double ms;
            RenderTexture[] decoded = CodecDecoder.Decode(file, decodeShader, out ms);
            foreach (RenderTexture t in decoded) t.Release();
            repeats.Add(RunLog.Num(ms, "F2"));
            yield return null;
        }

        string id = RunLog.Append("timing",
            "\"codec_file\": \"" + Codec + "\", \"how\": \"built player, vsync off, wall fills the screen, labels off, 5 rounds over all rows; "
            + "ms_per_frame = wall clock until the GPU has finished N frames / N (N = 600 per round, 30 for the per-pixel rows); "
            + "still rows: camera 0.9 m from the wall; moving rows: the camera path of Demo.PathPosition, 0.6 m from the wall, "
            + "from its first frame in every row; frames follow each other with no pause in every row; "
            + "the texel cache uses feedback when the GPU hands it over (no waiting); "
            + "decode = wall clock of upload + 12 dispatches + wait for the GPU\", "
            + "\"device\": \"" + SystemInfo.graphicsDeviceName + "\", \"unity\": \"" + Application.unityVersion + "\", "
            + "\"screen\": [" + Screen.width + ", " + Screen.height + "], "
            + "\"frame\": [" + string.Join(", ", frameRows) + "], "
            + "\"decode_first_ms\": " + RunLog.Num(sets[3].decodeMs, "F2") + ", "
            + "\"decode_repeat_ms\": [" + string.Join(", ", repeats) + "], "
            + "\"file_read_and_unpack_ms\": " + RunLog.Num(readMs, "F2"));
        Debug.Log("timing logged as " + id);
        Application.Quit();
    }

    static string Join(List<double> values)
    {
        var parts = new List<string>();
        foreach (double v in values) parts.Add(RunLog.Num(v));
        return string.Join(", ", parts);
    }

    // Waits until the GPU has finished everything queued so far: reads one texel back and waits for it.
    // The GPU runs its queue in order, so the read comes back only after all earlier work is done.
    static void WaitForGpu(RenderTexture oneTexel)
    {
        UnityEngine.Rendering.AsyncGPUReadback.Request(oneTexel).WaitForCompletion();
    }

    void OnDestroy()
    {
        // GPU buffers are not freed by the garbage collector.
        if (sets == null) return;
        foreach (MaterialSet set in sets)
        {
            if (set.cells != null) set.cells.Release();
            if (set.weights != null) set.weights.Release();
            if (set.cache != null) set.cache.Release();
        }
    }
}
