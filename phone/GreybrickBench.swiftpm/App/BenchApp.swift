// The screen of the phone benchmark. It only starts the runs in Core/ and shows what they return.
// Results are JSON lines in the form of results/runs.jsonl: share the file or copy the text to get them off the phone.
import SwiftUI
#if canImport(UIKit)
import UIKit
#endif

@main
struct BenchApp: App {
    var body: some Scene {
        WindowGroup { BenchScreen() }
    }
}

final class Runner: ObservableObject {
    @Published var running = false
    @Published var status = "Ready."
    @Published var summary: [String] = []
    @Published var resultsFile: URL? = nil
    @Published var jsonText = ""

    /// The Data folder inside the app. An app package may place its resources in the app itself or in a resource
    /// bundle next to it, so both are tried.
    static func dataFolder() -> URL? {
        var roots: [URL] = []
        if let r = Bundle.main.resourceURL { roots.append(r) }
        for bundle in Bundle.allBundles { if let r = bundle.resourceURL { roots.append(r) } }
        for u in Bundle.main.urls(forResourcesWithExtension: "bundle", subdirectory: nil) ?? [] {
            roots.append(u)
            if let r = Bundle(url: u)?.resourceURL { roots.append(r) }
        }
        for r in roots {
            let d = r.appendingPathComponent("Data")
            if FileManager.default.fileExists(atPath: d.appendingPathComponent("decode/meta.json").path) { return d }
        }
        return nil
    }

    static func line(_ r: Record) -> String {
        let name = r["name"] as? String ?? "?"
        // Every line gives the alone state first and the loaded state second (see Core/Support.swift).
        if let moving = r["moving_gpu_ms_mean"] as? Double, let holding = r["hold_gpu_ms"] as? Double, let cpu = r["moving_cpu_ms_mean"] as? Double {
            let most = r["moving_gpu_ms_max"] as? Double ?? 0
            let movingLoaded = r["moving_gpu_ms_mean_loaded"] as? Double ?? 0, holdingLoaded = r["hold_gpu_ms_loaded"] as? Double ?? 0
            return String(format: "%@: moving %.3f ms (most %.3f), still %.3f ms, CPU %.3f ms | loaded: moving %.3f ms, still %.3f ms",
                          name, moving, most, holding, cpu, movingLoaded, holdingLoaded)
        }
        let ms = r["gpu_ms_per_frame"] as? Double ?? 0, loaded = r["gpu_ms_per_frame_loaded"] as? Double ?? 0
        if let share = r["share_within_1_of_torch"] as? Double {
            return String(format: "%@: %.3f ms | loaded %.3f ms, %.4f%% within 1 step", name, ms, loaded, 100 * share)
        }
        return String(format: "%@: %.3f ms | loaded %.3f ms", name, ms, loaded)
    }

    func start(decode: Bool, cache: Bool, chain: Bool = false) {
        guard !running else { return }
        running = true
        summary = []
        keepAwake(true)
        DispatchQueue.global(qos: .userInitiated).async {
            var lines: [String] = []
            func say(_ text: String) { DispatchQueue.main.async { self.status = text } }
            func add(_ records: [Record]) {
                let json = records.map(jsonLine), short = records.map(Runner.line)
                lines += json
                DispatchQueue.main.async { self.summary += short }
            }
            do {
                guard let data = Runner.dataFolder() else { throw BenchError("the Data folder is not in the app; run scripts/phone_export.py and build again") }
                let gpu = try Gpu()
                if decode { add(try DecodeBench(gpu: gpu, folder: data.appendingPathComponent("decode")).run(progress: say)) }
                if cache { add(try CacheBench(gpu: gpu, folder: data.appendingPathComponent("cache")).run(progress: say)) }
                if chain { add(try ChainBench(gpu: gpu, folder: data.appendingPathComponent("chain")).run(progress: say)) }
                say("Done. Thermal state: " + thermalName() + ".")
            } catch {
                say("Failed: \(error)")
            }
            let text = lines.joined(separator: "\n") + (lines.isEmpty ? "" : "\n")
            var file: URL? = nil
            if !lines.isEmpty, let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
                let url = docs.appendingPathComponent("phone_runs.jsonl")
                if (try? text.write(to: url, atomically: true, encoding: .utf8)) != nil { file = url }
            }
            DispatchQueue.main.async {
                self.jsonText = text
                self.resultsFile = file
                self.running = false
                self.keepAwake(false)
            }
        }
    }

    func keepAwake(_ on: Bool) {
        #if canImport(UIKit)
        UIApplication.shared.isIdleTimerDisabled = on
        #endif
    }

    func copy() {
        #if canImport(UIKit)
        UIPasteboard.general.string = jsonText
        #endif
    }
}

struct BenchScreen: View {
    @StateObject private var runner = Runner()

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Greybrick phone benchmark").font(.headline)
            Text("Before a run: Low Power Mode off, charger unplugged or plugged in the same way for every run, other apps closed, the phone cool. Keep this app in front until it says Done.")
                .font(.footnote).foregroundColor(.secondary)
            HStack {
                Button("Decode cost") { runner.start(decode: true, cache: false) }
                Button("Texel cache") { runner.start(decode: false, cache: true) }
                Button("Both") { runner.start(decode: true, cache: true) }
            }
            .buttonStyle(.borderedProminent)
            .disabled(runner.running)
            HStack {
                Button("v2 decode") { runner.start(decode: false, cache: false, chain: true) }
            }
            .buttonStyle(.borderedProminent)
            .disabled(runner.running)
            HStack {
                if runner.running { ProgressView() }
                Text(runner.status).font(.subheadline)
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(Array(runner.summary.enumerated()), id: \.offset) { _, line in
                        Text(line).font(.system(.caption, design: .monospaced))
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            HStack {
                if let file = runner.resultsFile { ShareLink("Share results", item: file) }
                if !runner.jsonText.isEmpty { Button("Copy JSON") { runner.copy() } }
            }
            .disabled(runner.running)
        }
        .padding()
    }
}
