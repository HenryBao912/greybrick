using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using UnityEditor;
using UnityEngine;

// The second recipe (v2) in Unity, checked against Python and PyTorch.
//   1. The loader: the stream of latent bits and the weights that CodecFile.Load builds from the v2 file must have
//      the hashes that scripts/unity_export.py v2 computed from the trained model (unity/Reference/v2/export_check.json).
//   2. The decoder: every level decoded by CodecDecode.compute with the keyword CODEC_V2, read back from the GPU,
//      against the PyTorch decode of the same file (unity/Reference/v2/decode_level{k}.u8), value for value, and
//      against the original mip chain (StreamingAssets/hutong_wall/original), levels 0 to 5.
//   3. The time of the decode at load, the first recipe and v2 one after the other, two times each. The first time
//      of each includes the compile of its shader variant.
// Run from the menu (Demo > V2 Check) or in batch mode:
//   Unity -batchmode -projectPath unity -executeMethod V2Check.Run -quit
// RunV3c does the same three steps with the v3c file of the wall (scripts/unity_export.py v3c; the reference is
// unity/Reference/v3c). v3c is v2 with finer grids for mip levels 4 and smaller, read by the same shader.
//   Unity -batchmode -projectPath unity -executeMethod V2Check.RunV3c -quit
public static class V2Check
{
    const int ScoredLevels = 6;

    [Serializable] class Expected { public int words; public string words_sha256; public int weights; public string weights_sha256; public long counted_bytes; }

    static string Hash(Array values)
    {
        var bytes = new byte[values.Length * 4];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
    }

    [MenuItem("Demo/V2 Check")]
    public static void Run()
    {
        Check("v2");
    }

    [MenuItem("Demo/V3c Check")]
    public static void RunV3c()
    {
        Check("v3c");
    }

    static void Check(string recipe)
    {
        string folder = Path.Combine(Application.streamingAssetsPath, "hutong_wall_" + recipe);
        string firstFolder = Path.Combine(Application.streamingAssetsPath, "hutong_wall");
        string reference = Path.Combine(Application.dataPath, "../Reference/" + recipe);
        var decodeShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/CodecDecode.compute");
        var copy = new Material(Shader.Find("Hidden/CopyLevel"));

        // 1. The loader.
        CodecFile file = CodecFile.Load(folder);
        if (file.Recipe != recipe) throw new Exception(folder + " is a " + file.Recipe + " file, not " + recipe);
        var want = JsonUtility.FromJson<Expected>(File.ReadAllText(Path.Combine(reference, "export_check.json")));
        bool wordsMatch = file.packed.Length == want.words && Hash(file.packed) == want.words_sha256;
        bool weightsMatch = file.weights.Length == want.weights && Hash(file.weights) == want.weights_sha256;
        long counted = file.latentBytes + file.weightBytes;
        bool bytesMatch = counted == want.counted_bytes;

        // 3. The times: first recipe, v2, first recipe, v2. The textures of the last v2 decode are the ones checked.
        CodecFile firstFile = CodecFile.Load(firstFolder);
        var firstMs = new double[2];
        var v2Ms = new double[2];
        RenderTexture[] decoded = null;
        for (int round = 0; round < 2; round++)
        {
            foreach (RenderTexture t in CodecDecoder.Decode(firstFile, decodeShader, out firstMs[round])) t.Release();
            if (decoded != null) foreach (RenderTexture t in decoded) t.Release();
            decoded = CodecDecoder.Decode(file, decodeShader, out v2Ms[round]);
        }

        // 2. The decoder.
        var set = new MaterialSet { name = "Codec A " + recipe, color = decoded[0], normal = decoded[1], mask = decoded[2] };
        var psnr = new List<string>();
        var againstPyTorch = new List<string>();
        long differ = 0, values = 0;
        int largest = 0;
        for (int level = 0; level < file.levels; level++)
        {
            int size = file.size >> level;
            byte[] got = QualityCheck.ReadLevel(set, level, size, copy);
            if (level < ScoredLevels)
                psnr.Add(RunLog.Num(QualityCheck.Compare(got, File.ReadAllBytes(Path.Combine(firstFolder, "original/level" + level + ".u8"))).Psnr));
            QualityCheck.Difference d = QualityCheck.Compare(got, File.ReadAllBytes(Path.Combine(reference, "decode_level" + level + ".u8")));
            againstPyTorch.Add("{\"level\": " + level + ", \"values\": " + got.Length + ", \"differ\": " + d.differ
                + ", \"max_abs\": " + d.maxAbs + ", \"psnr\": " + RunLog.Num(d.Psnr) + "}");
            differ += d.differ;
            values += got.Length;
            largest = Math.Max(largest, d.maxAbs);
        }
        foreach (RenderTexture t in decoded) t.Release();
        bool ok = wordsMatch && weightsMatch && bytesMatch && largest <= 1;   // more than one 8-bit step is not rounding

        string id = RunLog.Append(recipe + "_check",
            "\"device\": \"" + SystemInfo.graphicsDeviceName + "\""
            + ", \"words\": " + file.packed.Length + ", \"words_match\": " + (wordsMatch ? "true" : "false")
            + ", \"weights\": " + file.weights.Length + ", \"weights_match\": " + (weightsMatch ? "true" : "false")
            + ", \"counted_bytes\": " + counted + ", \"bytes_match\": " + (bytesMatch ? "true" : "false")
            + ", \"bpp\": " + RunLog.Num(file.Bpp, "F6") + ", \"gpu_bytes\": " + file.GpuBytes
            + ", \"inputs\": " + file.inputs + ", \"layer1_start_bit\": " + file.layer1Start + ", \"weights_far\": " + file.weightsFar
            + ", \"layer0_fine_from\": " + file.layer0FineFrom
            + ", \"psnr_levels\": [" + string.Join(", ", psnr) + "]"
            + ", \"values\": " + values + ", \"differ_from_pytorch\": " + differ + ", \"max_abs\": " + largest
            + ", \"against_pytorch\": [" + string.Join(", ", againstPyTorch) + "]"
            + ", \"decode_ms_in_editor_first_recipe\": [" + RunLog.Num(firstMs[0], "F1") + ", " + RunLog.Num(firstMs[1], "F1") + "]"
            + ", \"decode_ms_in_editor_v2\": [" + RunLog.Num(v2Ms[0], "F1") + ", " + RunLog.Num(v2Ms[1], "F1") + "]"
            + ", \"first_recipe_gpu_bytes\": " + firstFile.GpuBytes);
        Debug.Log("V2Check " + recipe + " " + id + ": words " + wordsMatch + ", weights " + weightsMatch + ", bytes " + bytesMatch
            + ", " + differ + " of " + values + " values differ from PyTorch, largest " + largest
            + "; decode at load " + RunLog.Num(v2Ms[1], "F1") + " ms (first recipe " + RunLog.Num(firstMs[1], "F1") + " ms)");
        if (!ok) throw new Exception("V2Check " + recipe + " failed, see " + id);
    }
}
