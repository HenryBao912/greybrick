using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

// Reads every mode's textures back from the GPU and scores them.
//   every mode : all-channel PSNR against the reference mip chain, levels 0 to 5 (as evaluate.py does)
//   Codec A    : also against the PyTorch decode of the same file, all 12 levels: largest difference
//                in 8-bit steps, how many values differ, and the PSNR between the two decodes
// The references come from scripts/unity_export.py (StreamingAssets/hutong_wall/original and unity/Reference).
// Run from the menu (Demo > Quality Check) or in batch mode:
//   Unity -batchmode -projectPath unity -executeMethod QualityCheck.Run -quit
public static class QualityCheck
{
    const int ScoredLevels = 6;

    [MenuItem("Demo/Quality Check")]
    public static void Run()
    {
        Check("hutong_wall", "../Reference", "quality_check");
    }

    // The same check with the v2 file of the wall (scripts/unity_export.py v2). Its scores go to hutong_wall_v2/quality.json.
    //   Unity -batchmode -projectPath unity -executeMethod QualityCheck.RunV2 -quit
    [MenuItem("Demo/Quality Check, v2")]
    public static void RunV2()
    {
        Check("hutong_wall_v2", "../Reference/v2", "quality_check_v2");
    }

    // And with the v3c file of the wall (scripts/unity_export.py v3c). Its scores go to hutong_wall_v3c/quality.json.
    //   Unity -batchmode -projectPath unity -executeMethod QualityCheck.RunV3c -quit
    [MenuItem("Demo/Quality Check, v3c")]
    public static void RunV3c()
    {
        Check("hutong_wall_v3c", "../Reference/v3c", "quality_check_v3c");
    }

    static void Check(string codec, string referenceFolder, string recordName)
    {
        string folder = Path.Combine(Application.streamingAssetsPath, "hutong_wall");
        string codecFolder = Path.Combine(Application.streamingAssetsPath, codec);
        string reference = Path.Combine(Application.dataPath, referenceFolder);
        var decodeShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/CodecDecode.compute");
        var copy = new Material(Shader.Find("Hidden/CopyLevel"));
        var file = CodecFile.Load(codecFolder);
        List<MaterialSet> sets = MaterialSets.LoadAll(folder, decodeShader, null, null, codecFolder);

        var perSet = new List<string>();
        var level0 = new double[sets.Count - 1];        // every mode with textures
        bool ok = true;
        for (int s = 0; s < sets.Count; s++)
        {
            MaterialSet set = sets[s];
            if (set.perPixel) continue;                // no textures to read back; Shots.cs compares its picture instead
            bool isCodec = set.name == "Codec A";
            var psnr = new List<string>();
            var againstPyTorch = new List<string>();
            for (int level = 0; level < (isCodec ? file.levels : ScoredLevels); level++)
            {
                int size = file.size >> level;
                byte[] got = ReadLevel(set, level, size, copy);
                if (level < ScoredLevels)
                {
                    Difference d = Compare(got, File.ReadAllBytes(Path.Combine(folder, "original/level" + level + ".u8")));
                    psnr.Add(RunLog.Num(d.Psnr));
                    if (level == 0) level0[s] = d.Psnr;
                }
                if (isCodec)
                {
                    Difference d = Compare(got, File.ReadAllBytes(Path.Combine(reference, "decode_level" + level + ".u8")));
                    againstPyTorch.Add("{\"level\": " + level + ", \"values\": " + got.Length + ", \"differ\": " + d.differ
                        + ", \"max_abs\": " + d.maxAbs + ", \"psnr\": " + RunLog.Num(d.Psnr) + "}");
                    if (d.maxAbs > 1) ok = false;      // more than one 8-bit step is not rounding
                }
            }
            string line = "{\"name\": \"" + set.name + "\", \"file_bytes\": " + set.fileBytes
                + ", \"bpp\": " + RunLog.Num(set.fileBytes * 8.0 / ((double)file.size * file.size))
                + ", \"gpu_bytes\": " + set.gpuBytes + ", \"psnr_levels\": [" + string.Join(", ", psnr) + "]";
            if (isCodec) line += ", \"decode_ms_in_editor\": " + RunLog.Num(set.decodeMs, "F1")
                + ", \"against_pytorch\": [" + string.Join(", ", againstPyTorch) + "]";
            perSet.Add(line + "}");
        }

        string id = RunLog.Append(recordName, "\"codec_file\": \"" + codec + "\", \"psnr\": \"all 8 channels against the reference mip chain (original/level*.u8); 999 = identical\", "
            + "\"device\": \"" + SystemInfo.graphicsDeviceName + "\", \"sets\": [" + string.Join(", ", perSet) + "]");
        // The level-0 scores shown on screen, with the run they come from.
        var quality = new Demo.Quality { run_id = id, psnr_level0 = level0 };
        File.WriteAllText(Path.Combine(codecFolder, "quality.json"), JsonUtility.ToJson(quality, true));
        foreach (MaterialSet set in sets)
        {
            if (set.cells != null) set.cells.Release();
            if (set.weights != null) set.weights.Release();
        }
        Debug.Log("QualityCheck logged as " + id + (ok ? "" : " (FAILED: a difference above 1)"));
        if (!ok) throw new Exception("QualityCheck failed, see " + id);
    }

    // The 8 channels of one mip level as bytes, in the order of the Python code:
    // colour 3, normal 3, roughness, AO. Row 0 is the top of the image.
    public static byte[] ReadLevel(MaterialSet set, int level, int size, Material copy)
    {
        byte[] color = ReadTexture(set.color, level, size, copy);
        byte[] normal = ReadTexture(set.normal, level, size, copy);
        byte[] mask = ReadTexture(set.mask, level, size, copy);
        var all = new byte[size * size * 8];
        for (int i = 0; i < size * size; i++)
        {
            all[8 * i + 0] = color[4 * i + 0];
            all[8 * i + 1] = color[4 * i + 1];
            all[8 * i + 2] = color[4 * i + 2];
            if (set.normalInRA)
            {
                // ASTC normal mode: X in R, Y in A. Rebuild Z the way astcenc's decoder does.
                double x = normal[4 * i + 0] / 255.0 * 2.0 - 1.0, y = normal[4 * i + 3] / 255.0 * 2.0 - 1.0;
                double z = Math.Sqrt(Math.Max(0.0, 1.0 - x * x - y * y));
                all[8 * i + 3] = normal[4 * i + 0];
                all[8 * i + 4] = normal[4 * i + 3];
                all[8 * i + 5] = (byte)Math.Round((z * 0.5 + 0.5) * 255.0);
            }
            else
            {
                all[8 * i + 3] = normal[4 * i + 0];
                all[8 * i + 4] = normal[4 * i + 1];
                all[8 * i + 5] = normal[4 * i + 2];
            }
            all[8 * i + 6] = mask[4 * i + 1];   // roughness is in G
            all[8 * i + 7] = mask[4 * i + 0];   // AO is in R
        }
        return all;
    }

    // One mip level of one texture as RGBA bytes: copy it into an RGBA8 target of the same size, read that back.
    static byte[] ReadTexture(Texture texture, int level, int size, Material copy)
    {
        RenderTexture target = RenderTexture.GetTemporary(size, size, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
        copy.SetFloat("_Level", level);
        Graphics.Blit(texture, target, copy);
        AsyncGPUReadbackRequest request = AsyncGPUReadback.Request(target, 0, TextureFormat.RGBA32);
        request.WaitForCompletion();
        byte[] bytes = request.GetData<byte>().ToArray();
        RenderTexture.ReleaseTemporary(target);
        return bytes;
    }

    public struct Difference
    {
        public long differ;       // values that are not equal
        public int maxAbs;        // largest difference, in 8-bit steps
        public double squares;    // sum of squared differences
        public long count;
        // PSNR on values scaled to [0, 1]. 999 stands for "identical" (JSON has no infinity).
        public double Psnr { get { return squares == 0 ? 999.0 : 10.0 * Math.Log10(255.0 * 255.0 * count / squares); } }
    }

    public static Difference Compare(byte[] a, byte[] b)
    {
        if (a.Length != b.Length) throw new Exception("size mismatch: " + a.Length + " against " + b.Length);
        var d = new Difference { count = a.Length };
        for (int i = 0; i < a.Length; i++)
        {
            int diff = Math.Abs(a[i] - b[i]);
            if (diff != 0) d.differ++;
            if (diff > d.maxAbs) d.maxAbs = diff;
            d.squares += (double)diff * diff;
        }
        return d;
    }
}
