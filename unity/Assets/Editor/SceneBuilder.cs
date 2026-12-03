using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// Builds Assets/Scenes/Demo.unity from code, so the scene can be rebuilt and read as text:
// a camera, a directional light, and the wall with the Demo component.
// Run from the menu (Demo > Build Scene) or in batch mode:
//   Unity -batchmode -projectPath unity -executeMethod SceneBuilder.Run -quit
public static class SceneBuilder
{
    public const string ScenePath = "Assets/Scenes/Demo.unity";

    [MenuItem("Demo/Build Scene")]
    public static void Run()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        var cameraObject = new GameObject("Main Camera");
        cameraObject.tag = "MainCamera";
        var camera = cameraObject.AddComponent<Camera>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.08f, 0.08f, 0.1f);
        camera.fieldOfView = 60f;
        camera.nearClipPlane = 0.01f;
        cameraObject.transform.position = Demo.StartPosition;            // the wall is at z = 0 and faces -z

        var lightObject = new GameObject("Directional Light");
        var light = lightObject.AddComponent<Light>();
        light.type = LightType.Directional;
        light.intensity = 1f;
        lightObject.transform.rotation = Quaternion.Euler(30f, 25f, 0f);  // from the upper left, onto the wall

        var wall = new GameObject("Wall");
        wall.AddComponent<MeshFilter>();
        wall.AddComponent<MeshRenderer>();
        var demo = wall.AddComponent<Demo>();
        demo.decodeShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/CodecDecode.compute");
        demo.wallShader = Shader.Find("Demo/Wall");
        demo.cacheShader = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Shaders/TexelCache.compute");
        demo.feedbackShader = AssetDatabase.LoadAssetAtPath<Shader>("Assets/Shaders/CacheFeedback.shader");

        Directory.CreateDirectory("Assets/Scenes");
        EditorSceneManager.SaveScene(scene, ScenePath);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        Debug.Log("SceneBuilder saved " + ScenePath);
    }
}
