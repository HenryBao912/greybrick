using System.Collections.Generic;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

// Asks Unity what this machine supports and runs one small compute dispatch as proof.
// The result is one line in results/unity_runs.jsonl.
// Run from the menu (Demo > Env Check) or in batch mode:
//   Unity -batchmode -projectPath unity -executeMethod EnvCheck.Run -quit
public static class EnvCheck
{
    [MenuItem("Demo/Env Check")]
    public static void Run()
    {
        var o = new List<string>();
        void Add(string key, object value) { o.Add("\"" + key + "\": \"" + value + "\""); }

        Add("unity_version", Application.unityVersion);
        Add("graphics_device_type", SystemInfo.graphicsDeviceType);
        Add("graphics_device_name", SystemInfo.graphicsDeviceName);
        Add("editor_arch", System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture);
        Add("render_pipeline", GraphicsSettings.defaultRenderPipeline == null ? "built-in" : GraphicsSettings.defaultRenderPipeline.name);
        Add("color_space", PlayerSettings.colorSpace);
        Add("supports_compute_shaders", SystemInfo.supportsComputeShaders);
        Add("supports_async_gpu_readback", SystemInfo.supportsAsyncGPUReadback);
        // Timing: the GPU recorder gives per-pass times, FrameTimingManager gives whole frames.
        Add("supports_gpu_recorder", SystemInfo.supportsGpuRecorder);
        Add("frame_timing_enabled", FrameTimingManager.IsFeatureEnabled());
        // ASTC textures made at run time from astcenc files (the baseline).
        foreach (var f in new[] { TextureFormat.ASTC_4x4, TextureFormat.ASTC_5x5, TextureFormat.ASTC_6x6, TextureFormat.ASTC_8x8, TextureFormat.ASTC_10x10, TextureFormat.ASTC_12x12 })
            Add("texture_format_" + f, SystemInfo.SupportsTextureFormat(f));
        // Integer formats: refused for sampling (so no Texture2D), allowed for load and store.
        foreach (var f in new[] { GraphicsFormat.R16_UInt, GraphicsFormat.R32_UInt })
        {
            Add("sample_" + f, SystemInfo.IsFormatSupported(f, GraphicsFormatUsage.Sample));
            Add("loadstore_" + f, SystemInfo.IsFormatSupported(f, GraphicsFormatUsage.LoadStore));
        }
        // The decoded material is written by a compute shader into RGBA8 textures.
        Add("random_write_RGBA8", SystemInfo.SupportsRandomWriteOnRenderTextureFormat(RenderTextureFormat.ARGB32));

        // A real dispatch: 2-bit codes in, RGBA8 out, read back and compared on the CPU.
        var shader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Editor/EnvProbe.compute");
        Add("probe_shader_loaded", shader != null);
        if (shader != null && SystemInfo.supportsComputeShaders)
        {
            var codes = new ComputeBuffer(64, 4);                    // 64 cells, 4 bytes each
            var data = new uint[64];
            for (int i = 0; i < 64; i++) data[i] = (uint)(i % 16);   // latent 0 = i & 3, latent 1 = (i >> 2) & 3
            codes.SetData(data);
            var weights = new ComputeBuffer(2, 4);
            weights.SetData(new float[] { 0.25f, 0.75f });
            var target = new RenderTexture(8, 8, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
            target.enableRandomWrite = true;                         // a compute shader may write to it
            target.Create();

            int kernel = shader.FindKernel("Probe");
            shader.SetBuffer(kernel, "Codes", codes);
            shader.SetBuffer(kernel, "Weights", weights);
            shader.SetTexture(kernel, "Result", target);
            shader.Dispatch(kernel, 1, 1, 1);                        // one group of 8x8 threads

            var request = AsyncGPUReadback.Request(target);
            request.WaitForCompletion();
            var pixels = request.GetData<Color32>();
            int wrong = 0;
            for (int i = 0; i < 64; i++)
            {
                int a = (i % 16) & 3, b = ((i % 16) >> 2) & 3;
                var want = new Color32((byte)Mathf.RoundToInt(a * 255f / 3f), (byte)Mathf.RoundToInt(b * 255f / 3f), 64, 191);
                var got = pixels[i];
                if (got.r != want.r || got.g != want.g || got.b != want.b || got.a != want.a) wrong++;
            }
            Add("probe_wrong_texels_of_64", wrong);
            codes.Release();
            weights.Release();
            target.Release();
        }

        string id = RunLog.Append("env_check", "\"project\": \"unity/\", \"env\": {" + string.Join(", ", o) + "}");
        Debug.Log("EnvCheck logged as " + id);
    }
}
