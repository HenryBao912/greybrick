using UnityEditor;
using UnityEngine;

// The few project settings the demo depends on, in one place.
// Run from the menu (Demo > Apply Project Settings) or in batch mode:
//   Unity -batchmode -projectPath unity -executeMethod ProjectSetup.Run -quit
public static class ProjectSetup
{
    [MenuItem("Demo/Apply Project Settings")]
    public static void Run()
    {
        PlayerSettings.productName = "NeuralTextureDemo";
        // Lighting is computed in linear space. The colour map is stored in sRGB and marked as such.
        PlayerSettings.colorSpace = ColorSpace.Linear;
        PlayerSettings.enableFrameTimingStats = false;   // not used: its GPU time was not usable here (runs u0009 to u0014)
        // The built player opens in a 1920x1080 window.
        PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
        PlayerSettings.defaultScreenWidth = 1920;
        PlayerSettings.defaultScreenHeight = 1080;
        PlayerSettings.resizableWindow = true;
        AssetDatabase.SaveAssets();
        Debug.Log("ProjectSetup done: " + PlayerSettings.colorSpace);
    }
}
