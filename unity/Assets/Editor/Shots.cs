using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// Renders the demo scene to PNG files without entering Play mode: one picture per mode
// (results/figures/unity/). On-screen labels are not in these pictures.
// Also a check of the per-pixel mode: its picture must equal the picture of the decoded textures
// (same texels, same filtering), up to rounding. Logged in results/unity_runs.jsonl.
//   Unity -batchmode -projectPath unity -executeMethod Shots.Run -quit
// CheckV3c is only the check, with the v3c file of the wall (scripts/unity_export.py v3c). It writes no picture.
//   Unity -batchmode -projectPath unity -executeMethod Shots.CheckV3c -quit
public static class Shots
{
    [MenuItem("Demo/Save Pictures")]
    public static void Run()
    {
        Render(true, "per_pixel_picture_check");
    }

    [MenuItem("Demo/Per-pixel Check, v3c")]
    public static void CheckV3c()
    {
        Demo.Codec = "hutong_wall_v3c";
        Render(false, "per_pixel_picture_check_v3c");
    }

    static void Render(bool save, string recordName)
    {
        EditorSceneManager.OpenScene(SceneBuilder.ScenePath);
        var demo = Object.FindFirstObjectByType<Demo>();
        demo.Load();
        Camera camera = Camera.main;
        string folder = Path.GetFullPath(Path.Combine(Application.dataPath, "../../results/figures/unity"));
        if (save) Directory.CreateDirectory(folder);

        var target = new RenderTexture(1920, 1080, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        var picture = new Texture2D(1920, 1080, TextureFormat.RGB24, false);
        camera.targetTexture = target;
        // Three camera positions: the whole wall, close enough to see single texels, and the wall filling the screen.
        var positions = new[] { new Vector3(0f, 0f, -2.6f), new Vector3(0.2f, 0.1f, -0.12f), new Vector3(0f, 0f, -0.9f) };
        var names = new[] { "wall", "close", "full" };
        var checks = new System.Collections.Generic.List<string>();
        for (int p = 0; p < positions.Length; p++)
        {
            camera.transform.position = positions[p];
            byte[] decodedAtLoad = null;                                   // the picture of mode 4
            for (int s = 0; s < demo.sets.Count; s++)
            {
                demo.Show(s);
                // The texel cache starts empty: run its loop until the view is complete (a feedback picture
                // names the tiles, the next step decodes them).
                if (demo.sets[s].cache != null)
                    for (int i = 0; i < 100; i++) demo.StepCache(camera, true);
                camera.Render();
                RenderTexture.active = target;
                picture.ReadPixels(new Rect(0, 0, 1920, 1080), 0, 0);
                RenderTexture.active = null;
                if (save) File.WriteAllBytes(Path.Combine(folder, names[p] + "_" + (s + 1) + ".png"), picture.EncodeToPNG());

                byte[] pixels = picture.GetRawTextureData();
                if (demo.sets[s].name == "Codec A") decodedAtLoad = (byte[])pixels.Clone();
                if (demo.sets[s].perPixel)
                {
                    int maxAbs = 0, differ = 0;
                    for (int i = 0; i < pixels.Length; i++)
                    {
                        int d = System.Math.Abs(pixels[i] - decodedAtLoad[i]);
                        if (d > maxAbs) maxAbs = d;
                        if (d != 0) differ++;
                    }
                    checks.Add("{\"view\": \"" + names[p] + "\", \"values\": " + pixels.Length + ", \"differ\": " + differ + ", \"max_abs\": " + maxAbs + "}");
                }
            }
        }
        string id = RunLog.Append(recordName,
            "\"codec_file\": \"" + Demo.Codec + "\", \"what\": \"1920x1080 picture of the per-pixel mode against the picture of codec A decoded at load, 8-bit RGB values\", "
            + "\"views\": [" + string.Join(", ", checks) + "]");
        Debug.Log("Shots logged the per-pixel check as " + id);
        camera.targetTexture = null;
        foreach (MaterialSet set in demo.sets)
        {
            if (set.cells != null) set.cells.Release();
            if (set.weights != null) set.weights.Release();
            if (set.cache != null) set.cache.Release();
        }
        if (save) Debug.Log("Shots saved to " + folder);
    }
}
