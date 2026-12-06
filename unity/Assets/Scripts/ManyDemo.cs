using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

// The second scene: up to eight materials on screen at once, each on its own surface.
// Two ways to hold them on the GPU:
//   ASTC          three ASTC textures per material, at the same level-0 quality as codec A
//   texel cache   the latents and weights of every material, and ONE cache texture that all of them share
// The scene has eight places. With N materials, place p shows material p mod N, so the surfaces on screen are
// the same for every N and only the number of different materials changes.
// Three arrangements: a floor seen in perspective, walls that face the camera, and a walk past a row of walls.
// The data comes from scripts/unity_export.py materials (StreamingAssets/materials, not in git).
// Keys: 1 ASTC, 2 texel cache, N number of materials, A arrangement, F vsync.
public partial class ManyDemo : MonoBehaviour
{
    public ComputeShader decodeShader;   // Assets/Shaders/CodecDecode.compute
    public Shader wallShader;            // Assets/Shaders/Wall.shader
    public ComputeShader cacheShader;    // Assets/Shaders/TexelCache.compute
    public Shader feedbackShader;        // Assets/Shaders/CacheFeedback.shader

    public const int Places = 8;
    public const int WalkFrames = 600;   // frames for one pass along the row of walls: 16 m at 60 frames per second is 1.6 m/s
    // The eight materials of the headline table, in its order.
    public static readonly string[] Names = { "hutong_wall", "acg_tiles101", "acg_ground054", "acg_woodfloor051",
                                              "acg_fabric061", "acg_rock035", "acg_bark012", "standin_bricks" };
    public static readonly string[] Arrangements = { "floor", "walls", "walk" };
    public static readonly int[] Counts = { 1, 2, 4, 8 };
    public static readonly int[] Capacities = { 628, 1256, 2512 };

    public CodecFile[] files;            // the materials that are loaded
    public TexelCache cache;             // the cache the surfaces show in the cache mode
    public long astcBytes;               // ASTC blocks of all loaded materials (what the GPU stores)
    public int count;                    // materials loaded
    public string mode = "none";         // "astc", "cache" or "decoded"
    public string arrangement = "walls";

    Texture2D[][] astc;                  // per material: colour, normal, packed
    RenderTexture[][] decoded;           // per material, full decode at load: the reference of the checks only
    GameObject[] places;
    Material[] materials;                // one per place
    Mesh mesh;
    readonly List<TexelCache.Surface> surfaces = new List<TexelCache.Surface>();
    int pathFrame = -1;                  // the frame of the walk, or -1 for a still camera
    bool showLabels = true;
    double cpuSum;                       // texel cache: CPU time of its steps since the last reset of this sum
    long cpuSteps;

    void Start()
    {
        Application.runInBackground = true;
        Init();
        phone = Application.isMobilePlatform || RunLog.HasFlag("-phone");   // touch buttons and the phone's timing: ManyDemoPhone.cs
        if (phone) { StartPhone(); return; }
        if (RunLog.Argument("-memory") != null || RunLog.HasFlag("-timing") || RunLog.Argument("-shots") != null)
        {
            StartCoroutine(Runs());
            return;
        }
        LoadFiles(Places);
        LoadAstc();
        cache = NewCache(TexelCache.Capacity);
        Arrange("walls");
        Show("cache");
    }

    // The eight places. Called by Start, and by the editor checks, which do not enter Play mode.
    public void Init()
    {
        if (places != null) return;
        mesh = QuadMesh();
        places = new GameObject[Places];
        materials = new Material[Places];
        for (int p = 0; p < Places; p++)
        {
            places[p] = new GameObject("Place " + p);
            places[p].transform.parent = transform;
            places[p].hideFlags = HideFlags.DontSave;
            places[p].AddComponent<MeshFilter>().sharedMesh = mesh;
            materials[p] = new Material(wallShader);
            places[p].AddComponent<MeshRenderer>().sharedMaterial = materials[p];
        }
        Arrange(arrangement);
    }

    // A 2 m x 2 m quad facing -z, as the wall of the first scene. Row 0 of every texture is the top of the image.
    static Mesh QuadMesh()
    {
        var m = new Mesh();
        m.vertices = new[] { new Vector3(-1, -1, 0), new Vector3(1, -1, 0), new Vector3(-1, 1, 0), new Vector3(1, 1, 0) };
        m.uv = new[] { new Vector2(0, 1), new Vector2(1, 1), new Vector2(0, 0), new Vector2(1, 0) };
        m.normals = new[] { Vector3.back, Vector3.back, Vector3.back, Vector3.back };
        var tangent = new Vector4(1, 0, 0, -1);
        m.tangents = new[] { tangent, tangent, tangent, tangent };
        m.triangles = new[] { 0, 2, 1, 2, 3, 1 };
        return m;
    }

    // Where the eight surfaces are.
    //   floor   2 across and 4 deep, lying on the ground: 4 m x 8 m, seen at a slant
    //   walls   4 across and 2 high, facing the camera: 8 m x 4 m
    //   walk    8 in a row, facing the camera: 16 m long
    public void Arrange(string name)
    {
        arrangement = name;
        for (int p = 0; p < Places; p++)
        {
            Transform t = places[p].transform;
            if (name == "floor")
            {
                t.position = new Vector3(-1f + 2f * (p % 2), 0f, 1f + 2f * (p / 2));
                t.rotation = Quaternion.Euler(90f, 0f, 0f);          // the quad now faces up
            }
            else if (name == "walls")
            {
                t.position = new Vector3(-3f + 2f * (p % 4), 1f - 2f * (p / 4), 0f);
                t.rotation = Quaternion.identity;
            }
            else
            {
                t.position = new Vector3(1f + 2f * p, 0f, 0f);
                t.rotation = Quaternion.identity;
            }
        }
        RebuildSurfaces();
    }

    // The camera of an arrangement. frame: the frame of the walk (it goes to the end of the row and back, for ever).
    //   floor   1 m above the ground, looking 30 degrees down: the near edge is at the bottom of the picture
    //   walls   3.46 m away: the 4 m of the two rows fill the height of the picture; the walls sit between mip levels 1 and 2
    //   walk    1.2 m from the walls, between mip levels 0 and 1; 2.67 cm per frame
    public static void PlaceCamera(Camera camera, string name, int frame)
    {
        Transform t = camera.transform;
        if (name == "floor")
        {
            t.position = new Vector3(0f, 1f, -0.5f);
            t.rotation = Quaternion.Euler(30f, 0f, 0f);
        }
        else if (name == "walls")
        {
            t.position = new Vector3(0f, 0f, -3.46f);
            t.rotation = Quaternion.identity;
        }
        else
        {
            int f = frame % (2 * WalkFrames);
            float along = f < WalkFrames ? f / (float)(WalkFrames - 1) : (2 * WalkFrames - 1 - f) / (float)(WalkFrames - 1);
            t.position = new Vector3(16f * along, 0f, -1.2f);
            t.rotation = Quaternion.identity;
        }
    }

    // The set of files in StreamingAssets: "materials" is the first recipe (scripts/unity_export.py materials),
    // "materials_v2" the second recipe with its own ASTC baseline of the same quality (scripts/unity_export.py materials_v2).
    // A built player takes it from the command line: -materials materials_v2.
    public static string Root = "materials";
    static string Folder(int m)
    {
        string given = RunLog.Argument("-materials");
        if (given != null) Root = given;
        return Path.Combine(Path.Combine(Application.streamingAssetsPath, Root), Names[m]);
    }

    // Reads the codec A files of the first n materials. Nothing goes to the GPU yet.
    public void LoadFiles(int n)
    {
        count = n;
        files = new CodecFile[n];
        for (int m = 0; m < n; m++) files[m] = CodecFile.Load(Folder(m));
        RebuildSurfaces();
    }

    // ASTC: three textures per material, as a game ships them. The hardware decodes while sampling.
    // anisoLevel 0: plain trilinear filtering, also when the quality level forces anisotropic filtering on (the
    // project's does). The texel cache has no anisotropic filtering, so both modes are filtered the same way here.
    public void LoadAstc()
    {
        astc = new Texture2D[count][];
        astcBytes = 0;
        for (int m = 0; m < count; m++)
        {
            string folder = Path.Combine(Folder(m), "astc_same_quality");
            long c, n, p;
            astc[m] = new[] { AstcFile.LoadChain(folder, "color", files[m].levels, out c),
                              AstcFile.LoadChain(folder, "normal", files[m].levels, out n),
                              AstcFile.LoadChain(folder, "packed", files[m].levels, out p) };
            astcBytes += c + n + p;
            foreach (Texture2D t in astc[m]) t.anisoLevel = 0;
        }
    }

    // One texel cache for all loaded materials.
    // compressedCache: the cache texture is ASTC 4x4 (the built player sets it with -astc-cache).
    public bool compressedCache;
    public TexelCache NewCache(int capacity)
    {
        return new TexelCache(files, cacheShader, feedbackShader, capacity, compressedCache);
    }

    // Codec A decoded at load into ordinary textures: the reference picture of the checks. 67 MB per material.
    public void LoadDecoded()
    {
        decoded = new RenderTexture[count][];
        for (int m = 0; m < count; m++)
        {
            double ms;
            decoded[m] = CodecDecoder.Decode(files[m], decodeShader, out ms);
            foreach (RenderTexture t in decoded[m]) t.anisoLevel = 0;       // plain trilinear, as the cache
        }
    }

    // Puts one mode on every surface. Place p shows material p mod count.
    public void Show(string name)
    {
        mode = name;
        for (int p = 0; p < Places; p++)
        {
            Material material = materials[p];
            int m = p % count;
            material.DisableKeyword("TEXEL_CACHE");
            material.DisableKeyword("TEXEL_CACHE_ASTC");
            material.SetFloat("_UvScale", 1f);
            if (name == "cache")
            {
                material.EnableKeyword(cache.Keyword);
                cache.Bind(material, m);
            }
            else
            {
                Texture[] maps = name == "astc" ? (Texture[])astc[m] : decoded[m];
                material.SetTexture("_ColorMap", maps[0]);
                material.SetTexture("_NormalMap", maps[1]);
                material.SetTexture("_MaskMap", maps[2]);
                material.SetFloat("_NormalInRA", name == "astc" ? 1f : 0f);   // astcenc -normal keeps X and Y only
            }
        }
    }

    public void SetView(int index)
    {
        foreach (Material material in materials) material.SetFloat("_View", index);
    }

    void RebuildSurfaces()
    {
        surfaces.Clear();
        if (places == null || count == 0) return;
        for (int p = 0; p < Places; p++)
            surfaces.Add(new TexelCache.Surface { mesh = mesh, localToWorld = places[p].transform.localToWorldMatrix,
                                                  uvScale = 1f, material = p % count });
    }

    // The texel cache's work for one frame. Nothing happens in the other modes. wait: see TexelCache.Step.
    public void StepCache(Camera camera, bool wait)
    {
        if (mode != "cache" || cache == null) return;
        cache.Step(camera, surfaces, wait);
        cpuSum += cache.stepCpuMs;
        cpuSteps++;
    }

    // Frees everything that was loaded. other: caches that are not the current one.
    public void Unload(params TexelCache[] other)
    {
        if (astc != null)
            foreach (Texture2D[] maps in astc)
                foreach (Texture2D t in maps) DestroyImmediate(t);
        if (decoded != null)
            foreach (RenderTexture[] maps in decoded)
                foreach (RenderTexture t in maps) { t.Release(); DestroyImmediate(t); }
        if (cache != null) cache.Release();
        foreach (TexelCache c in other) if (c != null && c != cache) c.Release();
        astc = null;
        decoded = null;
        cache = null;
        files = null;
        count = 0;
        astcBytes = 0;
        mode = "none";
        surfaces.Clear();
    }

    void Update()
    {
        if (phone && PhoneUpdate()) return;
        if (count > 0 && mode != "none")
        {
            if (Input.GetKeyDown(KeyCode.Alpha1) && astc != null) Show("astc");
            if (Input.GetKeyDown(KeyCode.Alpha2) && cache != null) Show("cache");
            if (Input.GetKeyDown(KeyCode.A))
            {
                Arrange(Arrangements[(System.Array.IndexOf(Arrangements, arrangement) + 1) % Arrangements.Length]);
                pathFrame = arrangement == "walk" ? 0 : -1;
            }
            if (Input.GetKeyDown(KeyCode.C) && cache != null)
            {
                // The other kind of cache texture: two RGBA8 textures, or one ASTC 4x4 texture.
                string was = mode;
                cache.Release();
                compressedCache = !compressedCache;
                cache = NewCache(TexelCache.Capacity);
                Show(was);
            }
            if (Input.GetKeyDown(KeyCode.N))
            {
                int next = Counts[(System.Array.IndexOf(Counts, count) + 1) % Counts.Length];
                string was = mode;
                Unload();
                LoadFiles(next);
                LoadAstc();
                cache = NewCache(TexelCache.Capacity);
                Show(was);
            }
        }
        if (Input.GetKeyDown(KeyCode.F)) QualitySettings.vSyncCount = QualitySettings.vSyncCount == 0 ? 1 : 0;
        PlaceCamera(Camera.main, arrangement, Mathf.Max(pathFrame, 0));
        if (pathFrame >= 0) pathFrame++;
        StepCache(Camera.main, false);
    }

    static string Megabytes(long bytes) { return (bytes / 1e6).ToString("F2") + " MB"; }   // 1 MB = 10^6 bytes

    void OnGUI()
    {
        if (phone) { PhoneGui(); return; }
        if (!showLabels || count == 0) return;
        float scale = Screen.height / 1080f;
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));
        var text = new GUIStyle(GUI.skin.label) { fontSize = 18, richText = true, wordWrap = true };
        GUILayout.BeginArea(new Rect(12, 12, 760, 190), GUI.skin.box);
        GUILayout.Label(count + " material" + (count > 1 ? "s" : "") + ", arrangement: " + arrangement + ", mode: "
            + (mode == "astc" ? "ASTC at the same quality" : "codec A, one texel cache for all"), text);
        if (astc != null) GUILayout.Label("ASTC on the GPU: " + Megabytes(astcBytes), text);
        if (cache != null)
            GUILayout.Label("codec A on the GPU: " + Megabytes(cache.GpuBytes(Screen.width, Screen.height)) + "  (latents and weights "
                + Megabytes(cache.LatentBytes) + ", cache " + Megabytes(cache.CacheBytes) + ");  " + cache.Used + " of " + cache.Slots
                + " slots in use, " + cache.decodedLast + " tiles decoded this frame, " + cache.waitingLast + " waiting", text);
        if (cache != null)
            GUILayout.Label("cache texture: " + (cache.compressed ? "ASTC 4x4 (the tiles are compressed a second time)" : "two RGBA8 textures"), text);
        GUILayout.Label("keys: 1 ASTC, 2 texel cache, C cache texture RGBA8 or ASTC, N number of materials, A arrangement, F vsync", text);
        GUILayout.EndArea();
    }

    // Started from the command line of the built player; quits when done.
    //   -shots FOLDER   a picture of every arrangement with eight materials in the cache mode
    //   -memory ...     GPU memory of one configuration, computed and as Metal reports it (see Memory)
    //   -timing         frame time of both modes for 1, 2, 4 and 8 materials and three cache sizes
    IEnumerator Runs()
    {
        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = -1;
        Screen.SetResolution(1920, 1080, false);
        compressedCache = RunLog.HasFlag("-astc-cache");
        for (int i = 0; i < 30; i++) yield return null;
        var sync = new RenderTexture(1, 1, 0, RenderTextureFormat.ARGB32);
        sync.Create();

        string shots = RunLog.Argument("-shots");
        if (shots != null)
        {
            LoadFiles(Places);
            cache = NewCache(Capacities[Capacities.Length - 1]);
            Show("cache");
            foreach (string a in Arrangements)
            {
                Arrange(a);
                pathFrame = a == "walk" ? 0 : -1;
                for (int i = 0; i < 200; i++) yield return null;
                ScreenCapture.CaptureScreenshot(Path.Combine(shots, "many_" + a + (compressedCache ? "_astc_cache" : "") + ".png"));
                for (int i = 0; i < 5; i++) yield return null;
            }
            pathFrame = -1;
            Unload();
        }

        if (RunLog.Argument("-memory") != null) yield return Memory(sync);
        if (RunLog.HasFlag("-timing")) yield return Timing(sync);
        Application.Quit();
    }

    // Waits until the GPU has finished everything queued so far: reads one texel back and waits for it.
    static void WaitForGpu(RenderTexture oneTexel)
    {
        UnityEngine.Rendering.AsyncGPUReadback.Request(oneTexel).WaitForCompletion();
    }

    // GPU memory of ONE configuration, as Metal reports it for the process (GpuMemory.cs), next to the size
    // computed from the formats. One configuration per process, because memory that is freed does not come back
    // at once (the first try, run u0038, loaded one configuration after another in one process and got
    // differences that made no sense). The number of the process also moves by itself in steps of 4 MiB while
    // frames are drawn (the second try, u0042 and u0043, read it once before and once after and was off by tens
    // of MB). So each state is read 60 times, 5 frames apart, and the smallest value counts:
    //   600 frames with nothing loaded, then 60 reads: `before`
    //   load the configuration, 300 frames, then 60 reads: `loaded`;  measured = loaded - before
    //   -memory astc|cache|latents  -n N  [-capacity TILES]  -memrows FILE  [-memfinish]
    // latents: only the latent and weight buffers of N materials, to see what the buffers alone cost.
    // Each process adds its row to FILE. The one with -memfinish then logs all rows of FILE as one run.
    IEnumerator Memory(RenderTexture sync)
    {
        showLabels = false;
        string which = RunLog.Argument("-memory");
        int n = int.Parse(RunLog.Argument("-n"));
        int capacity = which == "cache" ? int.Parse(RunLog.Argument("-capacity")) : 0;
        string rowsFile = RunLog.Argument("-memrows");
        for (int i = 0; i < 600; i++) yield return null;
        long before = long.MaxValue, beforeMost = 0;
        for (int r = 0; r < 60; r++)
        {
            for (int i = 0; i < 5; i++) yield return null;
            WaitForGpu(sync);
            long now = GpuMemory.Allocated();
            if (now < before) before = now;
            if (now > beforeMost) beforeMost = now;
        }
        LoadFiles(n);
        long computed;
        string parts;
        ComputeBuffer[] onlyCells = null, onlyWeights = null;
        if (which == "astc")
        {
            LoadAstc();
            Show("astc");
            computed = astcBytes;
            parts = "\"astc_block_bytes\": " + astcBytes;
        }
        else if (which == "latents")
        {
            onlyCells = new ComputeBuffer[n];
            onlyWeights = new ComputeBuffer[n];
            computed = 0;
            for (int m = 0; m < n; m++)
            {
                CodecDecoder.Upload(files[m], out onlyCells[m], out onlyWeights[m]);
                computed += files[m].GpuBytes;
            }
            parts = "\"latent_and_weight_bytes\": " + computed;
        }
        else
        {
            cache = NewCache(capacity);
            Show("cache");
            computed = cache.GpuBytes(Screen.width, Screen.height);
            parts = "\"latent_and_weight_bytes\": " + cache.LatentBytes + ", \"cache_texture_bytes\": " + cache.CacheBytes
                + ", \"page_table_bytes\": " + cache.PageBytes + ", \"feedback_picture_bytes\": " + cache.FeedbackBytes(Screen.width, Screen.height)
                + ", \"cache_texture\": [" + cache.CacheWidth + ", " + cache.CacheHeight + "], \"slots\": " + cache.Slots
                + ", \"cache_is_astc\": " + (cache.compressed ? "true" : "false");
        }
        Arrange("walls");
        for (int i = 0; i < 300; i++) yield return null;
        long loaded = long.MaxValue, loadedMost = 0;
        for (int r = 0; r < 60; r++)
        {
            for (int i = 0; i < 5; i++) yield return null;
            WaitForGpu(sync);
            long now = GpuMemory.Allocated();
            if (now < loaded) loaded = now;
            if (now > loadedMost) loadedMost = now;
        }
        File.AppendAllText(rowsFile, "{\"materials\": " + n + ", \"mode\": \"" + which + "\", \"capacity_tiles\": " + capacity
            + ", \"computed_bytes\": " + computed + ", " + parts + ", \"metal_before\": " + before + ", \"metal_before_most\": " + beforeMost
            + ", \"metal_loaded\": " + loaded + ", \"metal_loaded_most\": " + loadedMost
            + ", \"measured_bytes\": " + (loaded - before) + "}\n");
        if (onlyCells != null)
            for (int m = 0; m < n; m++) { onlyCells[m].Release(); onlyWeights[m].Release(); }
        if (RunLog.HasFlag("-memfinish"))
        {
            string[] rows = File.ReadAllLines(rowsFile);
            string id = RunLog.Append("many_materials_memory",
                "\"material_set\": \"" + Root + "\", \"how\": \"built player, 1920x1080, the walls arrangement, one process per row; each state is read 60 times, 5 frames apart, "
                + "and the smallest value counts (metal_before, metal_loaded; the largest is given too); before = after 600 frames with nothing "
                + "loaded; loaded = after the configuration is loaded and 300 frames are drawn; measured_bytes = loaded - before, as "
                + "MTLDevice.currentAllocatedSize reports it for the whole process; computed_bytes = from the formats: ASTC blocks, or latents "
                + "(two cells of grid 0 per uint) + weights (32-bit floats) + the cache texture (two RGBA8; or, where cache_is_astc is true, "
                + "one ASTC 4x4 texture and what a frame's tiles pass through: the block texture and two small RGBA8 textures) + the page "
                + "table + the feedback picture (RGBA8 + 16-bit depth); mode latents = only the latent and weight buffers\", "
                + "\"device\": \"" + SystemInfo.graphicsDeviceName + "\", \"unity\": \"" + Application.unityVersion + "\", "
                + "\"screen\": [" + Screen.width + ", " + Screen.height + "], \"materials_in_order\": [\"" + string.Join("\", \"", Names) + "\"], "
                + "\"rows\": [" + string.Join(", ", rows) + "]");
            Debug.Log("memory logged as " + id);
        }
    }

    // Frame time. Every row is timed the same way as in the first scene: wall-clock time until the GPU has finished
    // 600 frames, divided by 600; frames follow each other with no pause, so the GPU is busy in every row.
    // floor and walls: the camera is still. walk: the camera goes along the row of walls and back.
    // The cache rows start from an empty cache and get 200 frames before the measured ones.
    IEnumerator Timing(RenderTexture sync)
    {
        showLabels = false;
        const int Rounds = 5, Settle = 200, Window = 600;
        var all = new List<string>();
        foreach (int n in Counts)
        {
            LoadFiles(n);
            LoadAstc();
            var caches = new TexelCache[Capacities.Length];
            for (int c = 0; c < caches.Length; c++) caches[c] = NewCache(Capacities[c]);
            int rowsCount = Arrangements.Length * (1 + caches.Length);
            var wall = new List<double>[rowsCount];
            var cpu = new List<double>[rowsCount];
            var decodedPerFrame = new List<double>[rowsCount];
            var droppedPerFrame = new List<double>[rowsCount];
            var waitingAtEnd = new List<double>[rowsCount];
            var usedAtEnd = new List<double>[rowsCount];
            for (int r = 0; r < rowsCount; r++)
            {
                wall[r] = new List<double>(); cpu[r] = new List<double>(); decodedPerFrame[r] = new List<double>();
                droppedPerFrame[r] = new List<double>(); waitingAtEnd[r] = new List<double>(); usedAtEnd[r] = new List<double>();
            }
            for (int round = 0; round < Rounds; round++)
            {
                for (int r = 0; r < rowsCount; r++)
                {
                    string a = Arrangements[r / (1 + caches.Length)];
                    int c = r % (1 + caches.Length) - 1;                   // -1: ASTC
                    Arrange(a);
                    if (c < 0) Show("astc");
                    else { cache = caches[c]; cache.Reset(); Show("cache"); }
                    pathFrame = a == "walk" ? 0 : -1;
                    for (int i = 0; i < Settle; i++) yield return null;
                    WaitForGpu(sync);
                    long decodedBefore = c < 0 ? 0 : cache.decodedTotal, droppedBefore = c < 0 ? 0 : cache.evictedTotal;
                    cpuSum = 0; cpuSteps = 0;
                    double start = Time.realtimeSinceStartupAsDouble;
                    for (int i = 0; i < Window; i++) yield return null;
                    WaitForGpu(sync);
                    wall[r].Add((Time.realtimeSinceStartupAsDouble - start) * 1000.0 / Window);
                    if (c >= 0)
                    {
                        cpu[r].Add(cpuSteps == 0 ? 0 : cpuSum / cpuSteps);
                        decodedPerFrame[r].Add((cache.decodedTotal - decodedBefore) / (double)Window);
                        droppedPerFrame[r].Add((cache.evictedTotal - droppedBefore) / (double)Window);
                        waitingAtEnd[r].Add(cache.waitingLast);
                        usedAtEnd[r].Add(cache.Used);
                    }
                    pathFrame = -1;
                }
            }
            for (int r = 0; r < rowsCount; r++)
            {
                string a = Arrangements[r / (1 + caches.Length)];
                int c = r % (1 + caches.Length) - 1;
                string rounds = Join(wall[r]);
                wall[r].Sort();
                string row = "{\"materials\": " + n + ", \"arrangement\": \"" + a + "\", \"mode\": \"" + (c < 0 ? "astc" : "cache")
                    + "\", \"capacity_tiles\": " + (c < 0 ? 0 : Capacities[c]) + (c < 0 ? "" : ", \"cache_is_astc\": " + (caches[c].compressed ? "true" : "false"))
                    + ", \"ms_per_frame_median\": " + RunLog.Num(wall[r][Rounds / 2]) + ", \"ms_per_frame_min\": " + RunLog.Num(wall[r][0])
                    + ", \"ms_per_frame_max\": " + RunLog.Num(wall[r][Rounds - 1]) + ", \"ms_per_frame_rounds\": [" + rounds + "]";
                if (c >= 0)
                    row += ", \"cache_step_cpu_ms_rounds\": [" + Join(cpu[r]) + "], \"tiles_decoded_per_frame_rounds\": [" + Join(decodedPerFrame[r])
                        + "], \"tiles_dropped_per_frame_rounds\": [" + Join(droppedPerFrame[r]) + "], \"tiles_waiting_at_end_rounds\": ["
                        + Join(waitingAtEnd[r]) + "], \"slots_in_use_at_end_rounds\": [" + Join(usedAtEnd[r]) + "]";
                all.Add(row + "}");
            }
            cache = null;
            Unload(caches);
            for (int i = 0; i < 30; i++) yield return null;
        }
        string id = RunLog.Append("many_materials_timing",
            "\"material_set\": \"" + Root + "\", \"cache_is_astc\": " + (compressedCache ? "true" : "false") + ", "
            + "\"how\": \"built player, vsync off, 1920x1080, labels off, 5 rounds over all rows of one number of materials; "
            + "ms_per_frame = wall clock until the GPU has finished 600 frames / 600, after 200 frames that are not counted; "
            + "frames follow each other with no pause in every row; floor and walls: still camera; walk: the camera goes along "
            + "the row of 8 walls (16 m in 600 frames) and back; every cache row starts from an empty cache; "
            + "cache_step_cpu_ms = mean CPU time of TexelCache.Step per frame (readback, tile manager, queueing the decode and the feedback draw); "
            + "the texel cache uses feedback when the GPU hands it over (no waiting)\", "
            + "\"device\": \"" + SystemInfo.graphicsDeviceName + "\", \"unity\": \"" + Application.unityVersion + "\", "
            + "\"screen\": [" + Screen.width + ", " + Screen.height + "], \"rows\": [" + string.Join(", ", all) + "]");
        Debug.Log("timing logged as " + id);
        showLabels = true;
    }

    static string Join(List<double> values)
    {
        var parts = new List<string>();
        foreach (double v in values) parts.Add(RunLog.Num(v));
        return string.Join(", ", parts);
    }

    void OnDestroy()
    {
        if (count > 0) Unload();
    }
}
