using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;

// The many-materials scene on a phone: touch buttons in place of the keys, and a timing run that fits a device
// whose screen is always synchronized (on iOS a frame is never shown faster than the display refreshes, so
// "frames per second with vsync off" does not exist there).
// The timing has three parts. Each writes one line to unity_phone_runs.jsonl in the app's Documents folder.
//   check          the picture of the ASTC cache against the picture of the RGBA8 cache, both complete:
//                  it shows that the GPU encoder and the copy into the ASTC texture work on this device
//   back to back   the Mac's method: frames follow each other with no pause, the time is the wall clock until the
//                  GPU has finished them. Here the frames are drawn into a texture of the screen's size, 50 inside
//                  one frame of the player, because nothing shown on the screen can go faster than its refresh.
//   on screen      the scene as a player sees it, at the display's rate: the time between frames, how many frames
//                  came late, and the GPU time per frame as Unity's FrameTimingManager reports it.
// Started by the "Run timing" button, or at launch with -autotime. Also runs on the Mac with -phone (a test of
// this code; its numbers are not phone numbers).
//   -rounds N      rounds of the back-to-back part (3)
//   -width N       draw N pixels wide and scale to the screen (the native size if not given)
//   -coolwait S    before the timing, wait until the phone's thermal state is "nominal", S seconds at most
//   -phonelog FILE the file to write (Documents/unity_phone_runs.jsonl if not given; on a phone, a name in Documents)
// Every record also says in what state the phone was (PhoneConditions): a run on a hot phone, in low power mode,
// during a call, or with the app sent to the background is not a measurement.
public partial class ManyDemo
{
    public static readonly int[] PhoneCapacities = { 628, 2512 };
    static readonly int[] PhoneScreenCounts = { 1, 8 };     // the on-screen part: the smallest and the largest number of materials

    bool phone;                  // touch buttons are shown (set in Start)
    bool phoneManual;            // the timing draws the frames itself: Update does nothing
    bool phoneRunning;           // a timing run is in progress: no buttons
    bool phoneHide;
    string phoneStatus = "", phoneReport = "";
    string phoneBad = "";        // records of this run whose conditions were not good
    int phoneCapacity = TexelCache.Capacity;
    int nativeWidth, nativeHeight;
    System.Action phonePending;  // what a button asked for; done in Update, not inside OnGUI
    readonly FrameTiming[] frameTiming = new FrameTiming[1];
    double liveInterval, liveGpu, liveLast;

    string PhoneLog
    {
        get
        {
            string given = PhoneArgument("-phonelog");
            if (given == null) return Path.Combine(Application.persistentDataPath, "unity_phone_runs.jsonl");
            return Application.isMobilePlatform ? Path.Combine(Application.persistentDataPath, Path.GetFileName(given)) : given;
        }
    }

    // The arguments of the launch, from three places, because it is not sure which of them a phone fills:
    // what .NET gives, what the system gives (NSProcessInfo), and the environment variable GREYBRICK_ARGS
    // (words with spaces between them). scripts/unity_phone.py gives the same words as arguments and in the variable.
    string[] phoneArgs;
    string[] PhoneArgs
    {
        get
        {
            if (phoneArgs != null) return phoneArgs;
            var all = new List<string>(System.Environment.GetCommandLineArgs());
            all.Add("|");
            all.AddRange((GreybrickArguments() ?? "").Split(new[] { '\n' }, System.StringSplitOptions.RemoveEmptyEntries));
            all.Add("|");
            all.AddRange((System.Environment.GetEnvironmentVariable("GREYBRICK_ARGS") ?? "").Split(new[] { ' ' }, System.StringSplitOptions.RemoveEmptyEntries));
            return phoneArgs = all.ToArray();
        }
    }

    string PhoneArgument(string name)
    {
        string[] args = PhoneArgs;
        for (int i = 0; i + 1 < args.Length; i++)
            if (args[i] == name) return args[i + 1];
        return null;
    }

    bool PhoneFlag(string name) { return System.Array.IndexOf(PhoneArgs, name) >= 0; }

    // A progress file next to the records (the same name, .log): what the app did and when, and every error
    // Unity logged. It answers "where did the run stop" when nobody watched the phone.
    string PhoneNotes { get { return Path.ChangeExtension(PhoneLog, ".log"); } }

    void PhoneNote(string text)
    {
        try { File.AppendAllText(PhoneNotes, System.DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff") + "  " + text + "\n"); }
        catch (System.Exception) { }
    }

    void PhoneLogMessage(string message, string stack, LogType type)
    {
        if (type == LogType.Log) return;
        if (++phoneErrors <= 200) PhoneNote(type + ": " + message + (type == LogType.Exception ? " | " + stack.Replace("\n", " | ") : ""));
    }
    int phoneErrors;

    // The state of the phone, from Assets/Plugins/iOS/GreybrickDevice.mm. -1 where there is no such thing.
#if UNITY_IOS && !UNITY_EDITOR
    [DllImport("__Internal")] static extern int GreybrickThermalState();
    [DllImport("__Internal")] static extern int GreybrickLowPowerMode();
    [DllImport("__Internal")] static extern int GreybrickActiveCalls();
    [DllImport("__Internal")] static extern string GreybrickArguments();
#else
    static string GreybrickArguments() { return ""; }
    static int GreybrickThermalState() { return -1; }
    static int GreybrickLowPowerMode() { return -1; }
    static int GreybrickActiveCalls() { return -1; }
#endif
    static readonly string[] ThermalNames = { "nominal", "fair", "serious", "critical" };
    int thermalStart, thermalWorst, callsWorst, interruptions;
    int thermalBeforeWait = -1;  // -coolwait: the thermal state when the run was asked for, and how long it waited
    double coolWaited;
    float batteryStart;

    static string Thermal(int state) { return state < 0 || state > 3 ? "null" : "\"" + ThermalNames[state] + "\""; }

    // Called when a part of the timing starts, and then before every row.
    void ConditionsStart()
    {
        thermalStart = thermalWorst = GreybrickThermalState();
        callsWorst = GreybrickActiveCalls();
        interruptions = 0;
        batteryStart = SystemInfo.batteryLevel;
    }

    void ConditionsSample()
    {
        thermalWorst = Mathf.Max(thermalWorst, GreybrickThermalState());
        callsWorst = Mathf.Max(callsWorst, GreybrickActiveCalls());
    }

    // The app lost the screen or the touch input (a call, a banner that was opened, the home screen).
    void OnApplicationPause(bool paused)
    {
        if (!phone) return;
        PhoneNote(paused ? "the app is paused (it left the screen)" : "the app runs again");
        if (paused && phoneRunning) interruptions++;
    }

    void OnApplicationFocus(bool focus)
    {
        if (!phone) return;
        PhoneNote(focus ? "the app has the input again" : "the app lost the input (a call, a system panel, another app)");
        if (!focus && phoneRunning) interruptions++;
    }

    // conditions_ok: nothing was seen that spoils a timing. It does not prove that nothing did.
    bool ConditionsOk()
    {
        return interruptions == 0 && thermalWorst <= 1 && callsWorst <= 0 && GreybrickLowPowerMode() <= 0;
    }

    string PhoneConditions()
    {
        ConditionsSample();
        int low = GreybrickLowPowerMode();
        return "\"material_set\": \"" + Root + "\", \"conditions_ok\": " + (ConditionsOk() ? "true" : "false")
            + ", \"thermal_state_start\": " + Thermal(thermalStart) + ", \"thermal_state_end\": " + Thermal(GreybrickThermalState())
            + ", \"thermal_state_worst\": " + Thermal(thermalWorst) + ", \"low_power_mode\": " + (low < 0 ? "null" : low > 0 ? "true" : "false")
            + ", \"calls_active_most\": " + (callsWorst < 0 ? "null" : callsWorst.ToString()) + ", \"app_interruptions\": " + interruptions
            + ", \"battery_level_start\": " + RunLog.Num(batteryStart, "F2")
            + ", \"thermal_state_before_cool_wait\": " + Thermal(thermalBeforeWait) + ", \"cool_wait_s\": " + RunLog.Num(coolWaited, "F0");
    }

    void StartPhone()
    {
        Application.logMessageReceived += PhoneLogMessage;
        PhoneNote("app started; arguments (.NET | system | GREYBRICK_ARGS): " + string.Join(" ", PhoneArgs) + "; screen " + Screen.width + "x"
            + Screen.height + "; thermal " + Thermal(GreybrickThermalState()) + "; low power " + GreybrickLowPowerMode() + "; calls " + GreybrickActiveCalls());
        Screen.sleepTimeout = SleepTimeout.NeverSleep;
        QualitySettings.vSyncCount = 1;
        Application.targetFrameRate = 120;       // iOS draws 30 frames per second unless it is asked for more
        nativeWidth = Screen.width;
        nativeHeight = Screen.height;
        string width = PhoneArgument("-width");
        if (width != null) SetWidth(int.Parse(width));
        string set = PhoneArgument("-materials");      // "materials_v2": the files of the second recipe
        if (set != null) Root = set;
        PhoneNote("material set: " + Root);
        PhoneLoad(Places, false, TexelCache.Capacity, "cache", "walls");
        PhoneNote("scene loaded");
        if (PhoneFlag("-autotime")) StartCoroutine(PhoneTiming());
    }

    void SetWidth(int width)
    {
        if (!Application.isMobilePlatform) return;
        Screen.SetResolution(width, Mathf.RoundToInt(width * (float)nativeHeight / nativeWidth), true);
    }

    // Loads n materials and one cache of the given kind and size, and shows them.
    void PhoneLoad(int n, bool compressed, int capacity, string show, string arrange)
    {
        Unload();
        LoadFiles(n);
        LoadAstc();
        compressedCache = compressed;
        phoneCapacity = capacity;
        cache = PhoneCache(capacity);
        Arrange(arrange);
        pathFrame = arrange == "walk" ? 0 : -1;
        Show(show);
    }

    // A cache as the phone code uses it: a tile that loses its slot in the step that gave it one is not decoded
    // (TexelCache.skipLostTiles).
    TexelCache PhoneCache(int capacity)
    {
        TexelCache c = NewCache(capacity);
        c.skipLostTiles = true;
        return c;
    }

    // Called first in Update. True: Update does nothing more in this frame.
    bool PhoneUpdate()
    {
        if (phonePending != null)
        {
            System.Action todo = phonePending;
            phonePending = null;
            todo();
        }
        if (!phoneRunning)
        {
            double now = Time.realtimeSinceStartupAsDouble;
            if (liveLast > 0) liveInterval = liveInterval == 0 ? (now - liveLast) * 1000.0 : 0.95 * liveInterval + 0.05 * (now - liveLast) * 1000.0;
            liveLast = now;
            FrameTimingManager.CaptureFrameTimings();
            if (FrameTimingManager.GetLatestTimings(1, frameTiming) > 0 && frameTiming[0].gpuFrameTime > 0)
                liveGpu = liveGpu == 0 ? frameTiming[0].gpuFrameTime : 0.95 * liveGpu + 0.05 * frameTiming[0].gpuFrameTime;
        }
        return phoneManual;
    }

    bool Pick(string label, bool selected, GUIStyle style, float width)
    {
        Color was = GUI.backgroundColor;
        GUI.backgroundColor = selected ? new Color(1f, 0.85f, 0.2f) : Color.white;
        bool pressed = GUILayout.Button(label, style, GUILayout.Height(40), GUILayout.Width(width));
        GUI.backgroundColor = was;
        return pressed;
    }

    void PhoneGui()
    {
        // A picture 440 units high, whatever the screen: a button of 40 units is about 7 mm on an iPhone.
        float s = Screen.height / 440f;
        GUI.matrix = Matrix4x4.Scale(new Vector3(s, s, 1f));
        Rect safe = Screen.safeArea;        // not under the camera island or the home bar
        var area = new Rect(safe.x / s + 6, (Screen.height - safe.yMax) / s + 6, safe.width / s - 12, safe.height / s - 12);
        var text = new GUIStyle(GUI.skin.label) { fontSize = 12, wordWrap = true };
        var button = new GUIStyle(GUI.skin.button) { fontSize = 13 };

        GUILayout.BeginArea(area);
        if (phoneRunning)
        {
            GUILayout.BeginVertical(GUI.skin.box, GUILayout.Width(360));
            GUILayout.Label(phoneStatus, text);
            GUILayout.EndVertical();
            GUILayout.EndArea();
            return;
        }
        if (phoneHide)
        {
            if (GUILayout.Button("buttons", button, GUILayout.Height(40), GUILayout.Width(80))) phoneHide = false;
            GUILayout.EndArea();
            return;
        }
        GUILayout.BeginVertical(GUI.skin.box, GUILayout.Width(Mathf.Min(area.width, 620)));
        string kind = mode == "astc" ? "ASTC at the same quality" : cache.compressed ? "codec A, texel cache stored as ASTC 4x4" : "codec A, texel cache in two RGBA8 textures";
        GUILayout.Label(count + " material" + (count > 1 ? "s" : "") + ", " + arrangement + ", " + kind + ".  " + Screen.width + "x" + Screen.height
            + ", " + (liveInterval > 0 ? (1000.0 / liveInterval).ToString("F0") : "?") + " frames/s"
            + (liveGpu > 0 ? ", GPU " + liveGpu.ToString("F2") + " ms per frame" : ""), text);
        GUILayout.Label("on the GPU: ASTC " + Megabytes(astcBytes) + ";  codec A " + Megabytes(cache.GpuBytes(Screen.width, Screen.height))
            + " (latents and weights " + Megabytes(cache.LatentBytes) + ", cache " + Megabytes(cache.CacheBytes) + ");  " + cache.Used + " of "
            + cache.Slots + " slots in use, " + cache.decodedLast + " tiles decoded this frame, " + cache.waitingLast + " waiting", text);
        if (phoneStatus != "") GUILayout.Label(phoneStatus, text);
        GUILayout.EndVertical();
        if (phoneReport != "")
        {
            GUILayout.BeginVertical(GUI.skin.box, GUILayout.Width(Mathf.Min(area.width, 620)));
            GUILayout.Label(phoneReport, text);
            GUILayout.EndVertical();
        }
        GUILayout.FlexibleSpace();

        int n = count;
        bool compressed = cache.compressed;
        int capacity = phoneCapacity;
        string shown = mode, arranged = arrangement;
        GUILayout.BeginHorizontal();
        if (Pick("ASTC", mode == "astc", button, 70)) phonePending = () => Show("astc");
        if (Pick("cache RGBA8", mode == "cache" && !compressed, button, 100))
            phonePending = () => { if (compressed) PhoneLoad(n, false, capacity, "cache", arranged); else Show("cache"); };
        if (Pick("cache ASTC", mode == "cache" && compressed, button, 100))
            phonePending = () => { if (!compressed) PhoneLoad(n, true, capacity, "cache", arranged); else Show("cache"); };
        GUILayout.Space(14);
        foreach (int c in Counts)
        {
            int next = c;
            if (Pick(c.ToString(), count == c, button, 44)) phonePending = () => PhoneLoad(next, compressed, capacity, shown, arranged);
        }
        GUILayout.Label(" materials", text, GUILayout.Height(40));
        GUILayout.EndHorizontal();
        GUILayout.BeginHorizontal();
        foreach (string a in Arrangements)
        {
            string next = a;
            if (Pick(a, arrangement == a, button, 60)) phonePending = () => { Arrange(next); pathFrame = next == "walk" ? 0 : -1; };
        }
        GUILayout.Space(14);
        foreach (int c in PhoneCapacities)
        {
            int next = c;
            if (Pick(c + " tiles", phoneCapacity == c, button, 84)) phonePending = () => PhoneLoad(n, compressed, next, shown, arranged);
        }
        GUILayout.Space(14);
        if (Application.isMobilePlatform && Pick(Screen.width == nativeWidth ? "full size" : "1920 wide", false, button, 84))
            phonePending = () => SetWidth(Screen.width == nativeWidth ? 1920 : nativeWidth);
        if (Pick("Run timing", false, button, 100)) phonePending = () => StartCoroutine(PhoneTiming());
        if (Pick("hide", false, button, 54)) phoneHide = true;
        GUILayout.EndHorizontal();
        GUILayout.EndArea();
    }

    // What the records say about the device. No name of the device and no serial number.
    string PhoneDevice()
    {
        return "\"device_model\": \"" + SystemInfo.deviceModel + "\", \"gpu\": \"" + SystemInfo.graphicsDeviceName + "\", \"os\": \""
            + SystemInfo.operatingSystem + "\", \"unity\": \"" + Application.unityVersion + "\", \"screen\": [" + Screen.width + ", " + Screen.height
            + "], \"refresh_hz\": " + RunLog.Num(Screen.currentResolution.refreshRateRatio.value, "F1")
            + ", \"quality_level\": \"" + QualitySettings.names[QualitySettings.GetQualityLevel()] + "\", \"screen_anti_aliasing\": " + QualitySettings.antiAliasing
            + ", \"battery_level\": " + RunLog.Num(SystemInfo.batteryLevel, "F2") + ", \"battery_status\": \"" + SystemInfo.batteryStatus + "\"";
    }

    string PhoneAppend(string name, string fields)
    {
        int lines = File.Exists(PhoneLog) ? File.ReadAllLines(PhoneLog).Length : 0;
        string id = "ui" + (lines + 1).ToString("D4");
        File.AppendAllText(PhoneLog, "{\"run_id\": \"" + id + "\", \"time\": \"" + System.DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss")
            + "\", \"method\": \"unity\", \"name\": \"" + name + "\", " + PhoneDevice() + ", " + PhoneConditions() + ", " + fields + "}\n");
        if (!ConditionsOk()) phoneBad += (phoneBad == "" ? "" : ", ") + id;
        PhoneNote("record " + id + " written: " + name + ", conditions_ok " + ConditionsOk());
        return id;
    }

    IEnumerator PhoneTiming()
    {
        if (phoneRunning) yield break;
        phoneRunning = true;
        phoneReport = "";
        phoneBad = "";
        phoneStatus = "timing starts";
        int rounds = int.Parse(PhoneArgument("-rounds") ?? "3");
        for (int i = 0; i < 10; i++) yield return null;

        // A warm phone runs its GPU slower. Wait with almost no work until it is cool, but not for ever.
        Camera main = Camera.main;
        int mask = main.cullingMask;
        double limit = double.Parse(PhoneArgument("-coolwait") ?? "0", System.Globalization.CultureInfo.InvariantCulture);
        thermalBeforeWait = GreybrickThermalState();
        coolWaited = 0;
        PhoneNote("timing asked for: rounds " + rounds + ", wait for a cool phone at most " + limit + " s, thermal " + Thermal(thermalBeforeWait));
        if (limit > 0 && thermalBeforeWait > 0)
        {
            phoneManual = true;
            main.cullingMask = 0;
            Application.targetFrameRate = 10;
            double start = Time.realtimeSinceStartupAsDouble;
            while (GreybrickThermalState() > 0 && coolWaited < limit)
            {
                phoneStatus = "the phone is warm (" + ThermalNames[Mathf.Clamp(GreybrickThermalState(), 0, 3)] + "): waiting until it is cool, "
                    + coolWaited.ToString("F0") + " of at most " + limit.ToString("F0") + " s";
                yield return new WaitForSecondsRealtime(2f);
                coolWaited = Time.realtimeSinceStartupAsDouble - start;
            }
            Application.targetFrameRate = 120;
            main.cullingMask = mask;
            for (int i = 0; i < 60; i++) yield return null;
            PhoneNote("waited " + coolWaited.ToString("F0") + " s for a cool phone; thermal now " + Thermal(GreybrickThermalState()));
        }

        // The frames of the check and of the back-to-back part are drawn by a second camera into a texture of the
        // screen's size. The camera of the screen draws nothing in that time; it only clears the screen.
        var target = new RenderTexture(Screen.width, Screen.height, 24, RenderTextureFormat.Default);
        target.Create();
        var sync = new RenderTexture(1, 1, 0, RenderTextureFormat.ARGB32);
        sync.Create();
        var cameraObject = new GameObject("Timing Camera");
        var timingCamera = cameraObject.AddComponent<Camera>();
        timingCamera.CopyFrom(main);
        timingCamera.enabled = false;
        timingCamera.targetTexture = target;
        main.cullingMask = 0;
        phoneManual = true;
        pathFrame = -1;
        var report = new System.Text.StringBuilder();

        PhoneNote("part 1 of 3 starts: check");
        yield return PhoneCheck(timingCamera, target, report);
        PhoneNote("part 2 of 3 starts: back to back");
        yield return PhoneBackToBack(timingCamera, sync, rounds, report);
        PhoneNote("part 3 of 3 starts: on screen");

        main.cullingMask = mask;
        phoneManual = false;
        timingCamera.targetTexture = null;
        Destroy(cameraObject);
        target.Release();
        Destroy(target);

        yield return PhoneOnScreen(report);

        sync.Release();
        Destroy(sync);
        PhoneLoad(Places, false, TexelCache.Capacity, "cache", "walls");
        if (phoneBad != "")
            report.Insert(0, "NOT A VALID RUN (" + phoneBad + "): the phone was hot, in low power mode or in a call, or the app lost the screen. Run it again.\n");
        phoneReport = report.ToString();
        phoneStatus = "timing done; the records are in Documents/" + Path.GetFileName(PhoneLog);
        phoneRunning = false;
        PhoneNote("timing done" + (phoneBad != "" ? "; NOT VALID: " + phoneBad : ""));
        Debug.Log("phone timing done\n" + phoneReport);
        if (PhoneFlag("-autotime") && !Application.isMobilePlatform) Application.Quit();
    }

    static double Psnr(Color32[] a, Color32[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            int r = a[i].r - b[i].r, g = a[i].g - b[i].g, bl = a[i].b - b[i].b;
            sum += r * r + g * g + bl * bl;
        }
        return sum == 0 ? 999 : 10.0 * System.Math.Log10(255.0 * 255.0 * 3.0 * a.Length / sum);
    }

    Color32[] Picture(Camera camera, RenderTexture target, Texture2D picture)
    {
        camera.Render();
        RenderTexture was = RenderTexture.active;
        RenderTexture.active = target;
        picture.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0);
        RenderTexture.active = was;
        return picture.GetPixels32();
    }

    // The check. Eight materials, a cache of 2,512 tiles that is filled until 70 feedback pictures in a row ask for
    // nothing new (a feedback picture asks one screen pixel in 64). Then the lit picture of each kind of cache and
    // of ASTC. If the encoder or the copy into the ASTC texture did not work on this GPU, the picture of the ASTC
    // cache would be far from the picture of the RGBA8 cache.
    IEnumerator PhoneCheck(Camera camera, RenderTexture target, System.Text.StringBuilder report)
    {
        ConditionsStart();
        Unload();
        LoadFiles(Places);
        LoadAstc();
        var picture = new Texture2D(target.width, target.height, TextureFormat.RGBA32, false);
        var rows = new List<string>();
        foreach (string a in new[] { "walls", "floor" })
        {
            Arrange(a);
            PlaceCamera(camera, a, 0);
            var pictures = new Color32[2][];
            var steps = new int[2];
            var complete = new bool[2];
            for (int k = 0; k < 2; k++)
            {
                phoneStatus = "check: " + a + ", " + (k == 0 ? "RGBA8 cache" : "ASTC cache");
                PhoneNote(phoneStatus);
                compressedCache = k == 1;
                cache = PhoneCache(2512);
                Show("cache");
                int quiet = 0;
                while (quiet < 70 && steps[k] < 2000)
                {
                    StepCache(camera, true);
                    quiet = cache.decodedLast == 0 && cache.waitingLast == 0 ? quiet + 1 : 0;
                    if (++steps[k] % 20 == 0) yield return null;
                }
                complete[k] = quiet >= 70;
                pictures[k] = Picture(camera, target, picture);
                cache.Release();
                cache = null;
            }
            Show("astc");
            Color32[] astcPicture = Picture(camera, target, picture);
            double psnr = Psnr(pictures[1], pictures[0]);
            rows.Add("{\"arrangement\": \"" + a + "\", \"psnr_astc_cache_to_rgba8_cache_db\": " + RunLog.Num(psnr, "F2")
                + ", \"psnr_rgba8_cache_to_astc_textures_db\": " + RunLog.Num(Psnr(pictures[0], astcPicture), "F2")
                + ", \"psnr_astc_cache_to_astc_textures_db\": " + RunLog.Num(Psnr(pictures[1], astcPicture), "F2")
                + ", \"steps_to_fill\": [" + steps[0] + ", " + steps[1] + "], \"cache_complete\": ["
                + (complete[0] ? "true" : "false") + ", " + (complete[1] ? "true" : "false") + "]}");
            report.AppendLine("check, " + a + ": picture of the ASTC cache against the RGBA8 cache " + psnr.ToString("F1") + " dB");
            yield return null;
        }
        compressedCache = false;
        Destroy(picture);
        string id = PhoneAppend("phone_many_cache_check",
            "\"how\": \"8 materials, a cache of 2512 tiles, filled until 70 feedback pictures in a row ask for nothing new; the lit picture at the "
            + "screen's size, drawn into a texture and read back; PSNR over the three 8-bit colour values of every pixel (999 = identical); "
            + "astc textures = ASTC at the same level-0 quality as codec A\", "
            + "\"compute_shaders\": " + (SystemInfo.supportsComputeShaders ? "true" : "false")
            + ", \"async_gpu_readback\": " + (SystemInfo.supportsAsyncGPUReadback ? "true" : "false")
            + ", \"astc_4x4\": " + (SystemInfo.SupportsTextureFormat(TextureFormat.ASTC_4x4) ? "true" : "false")
            + ", \"random_write_rgba32_uint\": " + (SystemInfo.SupportsRandomWriteOnRenderTextureFormat(RenderTextureFormat.ARGBInt) ? "true" : "false")
            + ", \"copy_texture_support\": \"" + SystemInfo.copyTextureSupport + "\""
            + ", \"frame_timing_manager\": " + (FrameTimingManager.IsFeatureEnabled() ? "true" : "false")
            + ", \"rows\": [" + string.Join(", ", rows) + "]");
        report.AppendLine("(record " + id + ")");
    }

    // One frame of the back-to-back part: the cache's step, the picture, and a mark that the GPU reaches when it
    // has finished this frame. At most two frames are in flight: the CPU waits for the mark of the frame before
    // the last one, as it would wait for a free picture of the screen.
    void VirtualFrame(Camera camera, string a, int frame, RenderTexture sync, Queue<AsyncGPUReadbackRequest> flight,
                      System.Diagnostics.Stopwatch cpuClock)
    {
        cpuClock.Start();
        PlaceCamera(camera, a, a == "walk" ? frame : 0);
        StepCache(camera, false);
        camera.Render();
        flight.Enqueue(AsyncGPUReadback.Request(sync));
        GL.Flush();
        cpuClock.Stop();
        while (flight.Count > 2) flight.Dequeue().WaitForCompletion();
    }

    static void Drain(Queue<AsyncGPUReadbackRequest> flight)
    {
        while (flight.Count > 0) flight.Dequeue().WaitForCompletion();
    }

    // Back to back. The rows and the frame counts are the Mac's (ManyDemo.Timing): 200 frames that are not counted,
    // then 600 that are; the walk starts at the first wall when the 200 start. A cache row starts from an empty cache.
    // The 600 frames are 12 groups of 50. The clock runs from the start of a group until the GPU has finished its
    // last frame; between groups the player shows one frame of its own (the progress text), which is not counted.
    IEnumerator PhoneBackToBack(Camera camera, RenderTexture sync, int rounds, System.Text.StringBuilder report)
    {
        const int Batch = 50, SettleBatches = 4, WindowBatches = 12;
        var all = new List<string>();
        var flight = new Queue<AsyncGPUReadbackRequest>();
        var clock = new System.Diagnostics.Stopwatch();
        var cpuClock = new System.Diagnostics.Stopwatch();
        ConditionsStart();
        foreach (int n in Counts)
        {
            PhoneNote("back to back: " + n + " materials; thermal " + Thermal(GreybrickThermalState()));
            Unload();
            LoadFiles(n);
            LoadAstc();
            var caches = new List<TexelCache>();
            foreach (int capacity in PhoneCapacities)
                for (int k = 0; k < 2; k++)
                {
                    compressedCache = k == 1;
                    TexelCache c = PhoneCache(capacity);
                    c.pollReadback = true;
                    caches.Add(c);
                }
            compressedCache = false;
            int perArrangement = 1 + caches.Count, rowsCount = Arrangements.Length * perArrangement;
            var wall = new List<double>[rowsCount];
            var cpuAll = new List<double>[rowsCount];
            var cpuStep = new List<double>[rowsCount];
            var decodedPerFrame = new List<double>[rowsCount];
            var droppedPerFrame = new List<double>[rowsCount];
            var waitingAtEnd = new List<double>[rowsCount];
            for (int r = 0; r < rowsCount; r++)
            {
                wall[r] = new List<double>(); cpuAll[r] = new List<double>(); cpuStep[r] = new List<double>();
                decodedPerFrame[r] = new List<double>(); droppedPerFrame[r] = new List<double>(); waitingAtEnd[r] = new List<double>();
            }
            for (int round = 0; round < rounds; round++)
                for (int r = 0; r < rowsCount; r++)
                {
                    string a = Arrangements[r / perArrangement];
                    int c = r % perArrangement - 1;                    // -1: ASTC
                    phoneStatus = "back to back: " + n + " material" + (n > 1 ? "s" : "") + ", round " + (round + 1) + " of " + rounds
                        + ", row " + (r + 1) + " of " + rowsCount;
                    ConditionsSample();
                    Arrange(a);
                    if (c < 0) Show("astc");
                    else { cache = caches[c]; cache.Reset(); Show("cache"); }
                    int frame = 0;
                    for (int b = 0; b < SettleBatches; b++)
                    {
                        for (int i = 0; i < Batch; i++) VirtualFrame(camera, a, frame++, sync, flight, cpuClock);
                        Drain(flight);
                        yield return null;
                    }
                    long decodedBefore = c < 0 ? 0 : cache.decodedTotal, droppedBefore = c < 0 ? 0 : cache.evictedTotal;
                    cpuSum = 0; cpuSteps = 0;
                    cpuClock.Reset();
                    double ms = 0;
                    for (int b = 0; b < WindowBatches; b++)
                    {
                        WaitForGpu(sync);                              // the player's own frame is finished and not counted
                        clock.Restart();
                        for (int i = 0; i < Batch; i++) VirtualFrame(camera, a, frame++, sync, flight, cpuClock);
                        Drain(flight);
                        ms += clock.Elapsed.TotalMilliseconds;
                        yield return null;
                    }
                    int frames = WindowBatches * Batch;
                    wall[r].Add(ms / frames);
                    cpuAll[r].Add(cpuClock.Elapsed.TotalMilliseconds / frames);
                    if (c >= 0)
                    {
                        cpuStep[r].Add(cpuSteps == 0 ? 0 : cpuSum / cpuSteps);
                        decodedPerFrame[r].Add((cache.decodedTotal - decodedBefore) / (double)frames);
                        droppedPerFrame[r].Add((cache.evictedTotal - droppedBefore) / (double)frames);
                        waitingAtEnd[r].Add(cache.waitingLast);
                    }
                }
            for (int r = 0; r < rowsCount; r++)
            {
                string a = Arrangements[r / perArrangement];
                int c = r % perArrangement - 1;
                string each = Join(wall[r]);
                wall[r].Sort();
                double median = wall[r][wall[r].Count / 2];
                string row = "{\"materials\": " + n + ", \"arrangement\": \"" + a + "\", \"mode\": \"" + (c < 0 ? "astc" : "cache")
                    + "\", \"capacity_tiles\": " + (c < 0 ? 0 : caches[c].capacity) + (c < 0 ? "" : ", \"cache_is_astc\": " + (caches[c].compressed ? "true" : "false"))
                    + ", \"ms_per_frame_median\": " + RunLog.Num(median) + ", \"ms_per_frame_min\": " + RunLog.Num(wall[r][0])
                    + ", \"ms_per_frame_max\": " + RunLog.Num(wall[r][wall[r].Count - 1]) + ", \"ms_per_frame_rounds\": [" + each
                    + "], \"cpu_ms_per_frame_rounds\": [" + Join(cpuAll[r]) + "]";
                if (c >= 0)
                    row += ", \"cache_step_cpu_ms_rounds\": [" + Join(cpuStep[r]) + "], \"tiles_decoded_per_frame_rounds\": [" + Join(decodedPerFrame[r])
                        + "], \"tiles_dropped_per_frame_rounds\": [" + Join(droppedPerFrame[r]) + "], \"tiles_waiting_at_end_rounds\": ["
                        + Join(waitingAtEnd[r]) + "]";
                all.Add(row + "}");
                if (n == Places)
                {
                    if (c < 0) report.Append("back to back, 8 materials, " + a + ", ms per frame: ASTC " + median.ToString("F2"));
                    else report.Append(", " + (caches[c].compressed ? "ASTC cache " : "cache ") + caches[c].capacity + ": " + median.ToString("F2"));
                    if (c == caches.Count - 1) report.AppendLine();
                }
            }
            cache = null;
            Unload(caches.ToArray());
            for (int i = 0; i < 10; i++) yield return null;
        }
        string id = PhoneAppend("phone_many_timing_back_to_back",
            "\"how\": \"frames drawn by a second camera into a texture of the screen's size (colour and a 24-bit depth buffer), 50 inside one frame "
            + "of the player; " + rounds + " rounds over all rows of one number of materials; ms_per_frame = wall clock from the start of a group of 50 "
            + "until the GPU has finished its last frame, summed over 12 groups / 600, after 4 groups (200 frames) that are not counted; between groups "
            + "the player shows one frame of its own (a cleared screen and the progress text), which is not counted and during which the GPU has "
            + "almost no work; at most two frames are in flight (the CPU waits for the frame before the last one); cpu_ms_per_frame = CPU time to "
            + "queue one frame (camera, the cache's step, the draw calls, the flush), the waits not counted; floor and walls: still camera; walk: the "
            + "camera goes along the row of 8 walls (16 m in 600 frames) and back; every cache row starts from an empty cache; the texel cache uses "
            + "feedback when the GPU hands it over (asked for in every frame); a tile that loses its slot in the step that gave it one is not "
            + "decoded (TexelCache.skipLostTiles; the Mac runs in unity_runs.jsonl decoded it to nowhere); cache_step_cpu_ms = mean CPU time of "
            + "TexelCache.Step per frame\", "
            + "\"rounds\": " + rounds + ", \"rows\": [" + string.Join(", ", all) + "]");
        report.AppendLine("(record " + id + ")");
    }

    static string Percentile(List<double> sorted, double p)
    {
        if (sorted.Count == 0) return "null";
        return RunLog.Num(sorted[Mathf.Min(sorted.Count - 1, (int)(p * sorted.Count))]);
    }

    // On screen: the player's own frames at the display's rate, drawn by Update as in the interactive mode.
    // 200 frames that are not counted, then 600. One round: 800 frames take 7 s at 120 frames per second.
    IEnumerator PhoneOnScreen(System.Text.StringBuilder report)
    {
        const int Settle = 200, Window = 600;
        double refreshMs = 1000.0 / Mathf.Max(1f, (float)Screen.currentResolution.refreshRateRatio.value);
        double targetMs = Application.targetFrameRate > 0 ? 1000.0 / Application.targetFrameRate : refreshMs;
        double expected = System.Math.Max(refreshMs, targetMs);
        var all = new List<string>();
        ConditionsStart();
        foreach (int n in PhoneScreenCounts)
        {
            PhoneNote("on screen: " + n + " materials; thermal " + Thermal(GreybrickThermalState()));
            Unload();
            LoadFiles(n);
            LoadAstc();
            var caches = new List<TexelCache>();
            foreach (int capacity in PhoneCapacities)
                for (int k = 0; k < 2; k++)
                {
                    compressedCache = k == 1;
                    caches.Add(PhoneCache(capacity));
                }
            compressedCache = false;
            int perArrangement = 1 + caches.Count, rowsCount = Arrangements.Length * perArrangement;
            for (int r = 0; r < rowsCount; r++)
            {
                string a = Arrangements[r / perArrangement];
                int c = r % perArrangement - 1;
                phoneStatus = "on screen: " + n + " material" + (n > 1 ? "s" : "") + ", row " + (r + 1) + " of " + rowsCount;
                ConditionsSample();
                Arrange(a);
                if (c < 0) Show("astc");
                else { cache = caches[c]; cache.Reset(); Show("cache"); }
                pathFrame = a == "walk" ? 0 : -1;
                for (int i = 0; i < Settle; i++) yield return null;
                long decodedBefore = c < 0 ? 0 : cache.decodedTotal;
                cpuSum = 0; cpuSteps = 0;
                var interval = new List<double>();
                var gpu = new List<double>();
                var cpuMain = new List<double>();
                int late = 0, mostWaiting = 0;
                double last = Time.realtimeSinceStartupAsDouble, sum = 0;
                for (int i = 0; i < Window; i++)
                {
                    yield return null;
                    double now = Time.realtimeSinceStartupAsDouble, d = (now - last) * 1000.0;
                    last = now;
                    interval.Add(d);
                    sum += d;
                    if (d > 1.5 * expected) late++;
                    if (c >= 0 && cache.waitingLast > mostWaiting) mostWaiting = cache.waitingLast;
                    FrameTimingManager.CaptureFrameTimings();
                    if (FrameTimingManager.GetLatestTimings(1, frameTiming) > 0)
                    {
                        if (frameTiming[0].gpuFrameTime > 0) gpu.Add(frameTiming[0].gpuFrameTime);
                        if (frameTiming[0].cpuMainThreadFrameTime > 0) cpuMain.Add(frameTiming[0].cpuMainThreadFrameTime);
                    }
                }
                interval.Sort();
                double gpuSum = 0;
                foreach (double g in gpu) gpuSum += g;
                gpu.Sort();
                cpuMain.Sort();
                string row = "{\"materials\": " + n + ", \"arrangement\": \"" + a + "\", \"mode\": \"" + (c < 0 ? "astc" : "cache")
                    + "\", \"capacity_tiles\": " + (c < 0 ? 0 : caches[c].capacity) + (c < 0 ? "" : ", \"cache_is_astc\": " + (caches[c].compressed ? "true" : "false"))
                    + ", \"frame_interval_ms_mean\": " + RunLog.Num(sum / Window) + ", \"frame_interval_ms_median\": " + Percentile(interval, 0.5)
                    + ", \"frame_interval_ms_p99\": " + Percentile(interval, 0.99) + ", \"frame_interval_ms_max\": " + RunLog.Num(interval[interval.Count - 1])
                    + ", \"frames_late\": " + late + ", \"gpu_ms_samples\": " + gpu.Count
                    + ", \"gpu_ms_mean\": " + (gpu.Count == 0 ? "null" : RunLog.Num(gpuSum / gpu.Count)) + ", \"gpu_ms_median\": " + Percentile(gpu, 0.5)
                    + ", \"gpu_ms_p99\": " + Percentile(gpu, 0.99) + ", \"gpu_ms_max\": " + (gpu.Count == 0 ? "null" : RunLog.Num(gpu[gpu.Count - 1]))
                    + ", \"cpu_main_thread_ms_median\": " + Percentile(cpuMain, 0.5);
                if (c >= 0)
                    row += ", \"cache_step_cpu_ms\": " + RunLog.Num(cpuSteps == 0 ? 0 : cpuSum / cpuSteps) + ", \"tiles_decoded_per_frame\": "
                        + RunLog.Num((cache.decodedTotal - decodedBefore) / (double)Window) + ", \"tiles_waiting_at_end\": " + cache.waitingLast
                        + ", \"tiles_waiting_most\": " + mostWaiting;
                all.Add(row + "}");
                if (n == Places)
                {
                    string cell = (gpu.Count == 0 ? "no GPU time" : "GPU " + gpu[gpu.Count / 2].ToString("F2")) + (late > 0 ? " (" + late + " late)" : "");
                    if (c < 0) report.Append("on screen, 8 materials, " + a + ", ms per frame: ASTC " + cell);
                    else report.Append(", " + (caches[c].compressed ? "ASTC cache " : "cache ") + caches[c].capacity + ": " + cell);
                    if (c == caches.Count - 1) report.AppendLine();
                }
                pathFrame = -1;
            }
            cache = null;
            Unload(caches.ToArray());
            for (int i = 0; i < 10; i++) yield return null;
        }
        string id = PhoneAppend("phone_many_timing_on_screen",
            "\"how\": \"the player's own frames on the screen, at the display's rate; one small text label is drawn; one round; per row 200 frames "
            + "that are not counted, then 600; frame_interval_ms = wall clock between two frames; frames_late = frames whose interval is more than "
            + "1.5 times the expected one; gpu_ms = FrameTiming.gpuFrameTime of Unity's FrameTimingManager, one value per frame where it gave one "
            + "(gpu_ms_samples); cpu_main_thread_ms = FrameTiming.cpuMainThreadFrameTime; floor and walls: still camera; walk: the camera goes along "
            + "the row of 8 walls (16 m in 600 frames) and back; every cache row starts from an empty cache; a tile that loses its slot in the step that "
            + "gave it one is not decoded (TexelCache.skipLostTiles); the GPU has a pause between frames in "
            + "this part, so its clock may be lower than in the back-to-back part\", "
            + "\"target_frame_rate\": " + Application.targetFrameRate + ", \"expected_interval_ms\": " + RunLog.Num(expected)
            + ", \"rows\": [" + string.Join(", ", all) + "]");
        report.AppendLine("(record " + id + ")");
    }
}
