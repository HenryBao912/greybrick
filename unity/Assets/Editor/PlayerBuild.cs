using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

// Builds the demo as a macOS app: unity/Build/NeuralTextureDemo.app.
// Run from the menu (Demo > Build Player) or in batch mode:
//   Unity -batchmode -projectPath unity -executeMethod PlayerBuild.Run -quit
// Timing run of the built app (about 2 minutes; logs one line to results/unity_runs.jsonl, then quits):
//   unity/Build/NeuralTextureDemo.app/Contents/MacOS/NeuralTextureDemo -timing -runlog <repo>/results/unity_runs.jsonl
// Screenshots of every mode with the labels:
//   unity/Build/NeuralTextureDemo.app/Contents/MacOS/NeuralTextureDemo -shots <folder>
public static class PlayerBuild
{
    [MenuItem("Demo/Build Player")]
    public static void Run()
    {
        ProjectSetup.Run();
        BuildReport report = BuildPipeline.BuildPlayer(new[] { SceneBuilder.ScenePath }, "Build/NeuralTextureDemo.app",
                                                       BuildTarget.StandaloneOSX, BuildOptions.None);
        Debug.Log("PlayerBuild " + report.summary.result + ", " + report.summary.totalSize + " bytes");
        if (report.summary.result != BuildResult.Succeeded) throw new System.Exception("player build failed");
    }
}
