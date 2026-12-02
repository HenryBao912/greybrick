// swift-tools-version: 5.9

// The phone benchmark as an app package. Open this folder in Xcode, pick a development team in the app
// settings, and run it on the phone. The measurements are in Core/, the screen is App/BenchApp.swift, and the
// data the app carries is Data/ (written by scripts/phone_export.py; not in git).
import PackageDescription
import AppleProductTypes

let package = Package(
    name: "GreybrickBench",
    platforms: [
        .iOS("16.0")
    ],
    products: [
        .iOSApplication(
            name: "GreybrickBench",
            targets: ["AppModule"],
            bundleIdentifier: "bench.greybrick.phone",
            teamIdentifier: "",
            displayVersion: "1.0",
            bundleVersion: "1",
            appIcon: .placeholder(icon: .gamepad),
            accentColor: .presetColor(.blue),
            supportedDeviceFamilies: [
                .phone,
                .pad
            ],
            supportedInterfaceOrientations: [
                .portrait,
                .landscapeRight,
                .landscapeLeft
            ]
        )
    ],
    targets: [
        .executableTarget(
            name: "AppModule",
            path: ".",
            resources: [
                .copy("Data")
            ]
        )
    ]
)
