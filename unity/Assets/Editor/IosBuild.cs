#if UNITY_IOS
using System.IO;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.iOS.Xcode;
using UnityEngine;

// The many-materials scene as an Xcode project for an iPhone: unity/Build/ios (not in git).
//   Unity -batchmode -buildTarget iOS -projectPath unity -executeMethod IosBuild.Run -quit
// This file is compiled only when the build target is iOS, because it needs Unity's iOS module.
// The settings below are set for this build only. scripts/unity_phone.py, which runs the build, puts
// ProjectSettings.asset back afterwards, and it also signs, installs and starts the app.
// No team is written here: the signing team is given to xcodebuild on its command line.
public static class IosBuild
{
    public const string BundleId = "bench.greybrick.unity";
    public const string Folder = "Build/ios";

    public static void Run()
    {
        if (!File.Exists(ManyBuild.ScenePath)) ManyBuild.Scene();
        PlayerSettings.productName = "GreybrickUnity";
        PlayerSettings.colorSpace = ColorSpace.Linear;
        PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.iOS, BundleId);
        PlayerSettings.SetScriptingBackend(NamedBuildTarget.iOS, ScriptingImplementation.IL2CPP);
        PlayerSettings.iOS.sdkVersion = iOSSdkVersion.DeviceSDK;
        PlayerSettings.iOS.appleEnableAutomaticSigning = true;
        PlayerSettings.defaultInterfaceOrientation = UIOrientation.LandscapeLeft;
        PlayerSettings.enableFrameTimingStats = true;     // the on-screen part of the phone's timing reads the GPU time per frame

        BuildReport report = BuildPipeline.BuildPlayer(new[] { ManyBuild.ScenePath }, Folder, BuildTarget.iOS, BuildOptions.None);
        Debug.Log("IosBuild " + report.summary.result + ", " + report.summary.totalSize + " bytes");
        if (report.summary.result != BuildResult.Succeeded) throw new System.Exception("iOS build failed");

        // Info.plist: the Documents folder can be read from a computer (the timing writes its records there),
        // and the display may run at 120 Hz.
        string path = Path.Combine(Folder, "Info.plist");
        var plist = new PlistDocument();
        plist.ReadFromFile(path);
        plist.root.SetBoolean("UIFileSharingEnabled", true);
        plist.root.SetBoolean("LSSupportsOpeningDocumentsInPlace", true);
        plist.root.SetBoolean("CADisableMinimumFrameDurationOnPhone", true);
        plist.root.SetBoolean("ITSAppUsesNonExemptEncryption", false);
        plist.WriteToFile(path);
        Debug.Log("IosBuild wrote " + path);

        // Assets/Plugins/iOS/GreybrickDevice.mm asks CallKit whether a call is active.
        string projectPath = PBXProject.GetPBXProjectPath(Folder);
        var project = new PBXProject();
        project.ReadFromFile(projectPath);
        project.AddFrameworkToProject(project.GetUnityFrameworkTargetGuid(), "CallKit.framework", false);
        project.WriteToFile(projectPath);
    }
}
#endif
