using System;
using System.IO;
using System.Security.Cryptography;
using UnityEditor;
using UnityEngine;

// Checks the C# loader against Python before any shader exists.
// scripts/unity_export.py wrote the SHA-256 of the cells and of the weights as the trainer sees them
// (unity/Reference/export_check.json). The arrays CodecFile.Load builds must give the same hashes.
// Run from the menu (Demo > Loader Check) or in batch mode:
//   Unity -batchmode -projectPath unity -executeMethod LoaderCheck.Run -quit
public static class LoaderCheck
{
    [Serializable] class Expected { public int cells; public string cells_sha256; public int weights; public string weights_sha256; public long counted_bytes; }

    // SHA-256 of an array's raw bytes (4 bytes per element), as lowercase hex.
    static string Hash(Array values)
    {
        var bytes = new byte[values.Length * 4];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
    }

    [MenuItem("Demo/Loader Check")]
    public static void Run()
    {
        var file = CodecFile.Load(Path.Combine(Application.streamingAssetsPath, "hutong_wall"));
        string reference = Path.Combine(Application.dataPath, "../Reference/export_check.json");
        var want = JsonUtility.FromJson<Expected>(File.ReadAllText(reference));

        bool cellsMatch = file.cells.Length == want.cells && Hash(file.cells) == want.cells_sha256;
        bool weightsMatch = file.weights.Length == want.weights && Hash(file.weights) == want.weights_sha256;
        long counted = file.latentBytes + file.weightBytes;
        bool bytesMatch = counted == want.counted_bytes;

        string id = RunLog.Append("loader_check",
            "\"cells\": " + file.cells.Length + ", \"cells_match\": " + (cellsMatch ? "true" : "false")
            + ", \"weights\": " + file.weights.Length + ", \"weights_match\": " + (weightsMatch ? "true" : "false")
            + ", \"counted_bytes\": " + counted + ", \"bytes_match\": " + (bytesMatch ? "true" : "false")
            + ", \"bpp\": " + file.Bpp.ToString("F6", System.Globalization.CultureInfo.InvariantCulture)
            + ", \"size\": " + file.size + ", \"levels\": " + file.levels + ", \"inputs\": " + file.inputs
            + ", \"grid_size\": [" + string.Join(", ", file.gridSize) + "]"
            + ", \"grid_offset\": [" + string.Join(", ", file.gridOffset) + "]");
        Debug.Log("LoaderCheck " + id + ": cells " + cellsMatch + ", weights " + weightsMatch + ", bytes " + bytesMatch);
        if (!cellsMatch || !weightsMatch || !bytesMatch) throw new Exception("LoaderCheck failed, see " + id);
    }
}
