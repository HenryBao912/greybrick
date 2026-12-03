using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

// The second scene, Assets/Scenes/Materials.unity: a camera, a light and the ManyDemo component, built from code.
// Demo.unity and the build settings of the first scene are not touched.
//   Unity -batchmode -projectPath unity -executeMethod ManyBuild.Scene -quit
//   Unity -batchmode -projectPath unity -executeMethod ManyBuild.Player -quit     builds unity/Build/ManyMaterials.app
// Runs of the built app (each logs one line to results/unity_runs.jsonl, then quits):
//   unity/Build/ManyMaterials.app/Contents/MacOS/NeuralTextureDemo -memory astc|cache|latents -n N [-capacity TILES] -memrows FILE [-memfinish] -runlog ...
//     (one configuration per process; see ManyDemo.Memory and docs/unity-demo.md for the loop over all of them)
//   unity/Build/ManyMaterials.app/Contents/MacOS/NeuralTextureDemo -timing -runlog <repo>/results/unity_runs.jsonl
//   unity/Build/ManyMaterials.app/Contents/MacOS/NeuralTextureDemo -shots <folder>
public static class ManyBuild
{
    public const string ScenePath = "Assets/Scenes/Materials.unity";

    [MenuItem("Demo/Build Materials Scene")]
    public static void Scene()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        var cameraObject = new GameObject("Main Camera");
        cameraObject.tag = "MainCamera";
        var camera = cameraObject.AddComponent<Camera>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.08f, 0.08f, 0.1f);
        camera.fieldOfView = 60f;
        camera.nearClipPlane = 0.01f;
        ManyDemo.PlaceCamera(camera, "walls", 0);

        var lightObject = new GameObject("Directional Light");
        var light = lightObject.AddComponent<Light>();
        light.type = LightType.Directional;
        light.intensity = 1f;
        lightObject.transform.rotation = Quaternion.Euler(30f, 25f, 0f);  // from the upper left: onto the walls and onto the floor

        var root = new GameObject("Materials");
        var demo = root.AddComponent<ManyDemo>();
        demo.decodeShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/CodecDecode.compute");
        demo.wallShader = Shader.Find("Demo/Wall");
        demo.cacheShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/TexelCache.compute");
        demo.feedbackShader = AssetDatabase.LoadAssetAtPath<Shader>("Assets/Shaders/CacheFeedback.shader");

        Directory.CreateDirectory("Assets/Scenes");
        EditorSceneManager.SaveScene(scene, ScenePath);
        Debug.Log("ManyBuild saved " + ScenePath);
    }

    [MenuItem("Demo/Build Materials Player")]
    public static void Player()
    {
        ProjectSetup.Run();
        if (!File.Exists(ScenePath)) Scene();
        BuildReport report = BuildPipeline.BuildPlayer(new[] { ScenePath }, "Build/ManyMaterials.app",
                                                       BuildTarget.StandaloneOSX, BuildOptions.None);
        Debug.Log("ManyBuild player " + report.summary.result + ", " + report.summary.totalSize + " bytes");
        if (report.summary.result != BuildResult.Succeeded) throw new System.Exception("player build failed");
    }
}
