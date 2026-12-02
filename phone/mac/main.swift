// The phone benchmark's core on the Mac: the same Swift files the iOS app compiles, driven from the command line,
// so the code a phone will run is checked against the recorded Mac runs first.
//
// Build:  swiftc -O phone/GreybrickBench.swiftpm/Core/*.swift phone/mac/main.swift -o out/phone_bench
// Run:    out/phone_bench DATA decode [FRAMES]            stage 1, one JSON line per run
//         out/phone_bench DATA cache [REPEATS] [DUMP]     stage 2; DUMP = a folder for the last frame of every run
//         out/phone_bench DATA lookups EXPORT             the lookups this code computes against the ones
//                                                         scripts/cache_demo.py exported (EXPORT = out/cache_demo)
// DATA = phone/GreybrickBench.swiftpm/Data (written by scripts/phone_export.py). Progress goes to stderr.
import Foundation

let args = CommandLine.arguments
guard args.count >= 3 else {
    print("usage: phone_bench DATA decode [FRAMES] | cache [REPEATS] [DUMP] | lookups EXPORT")
    exit(1)
}
let data = URL(fileURLWithPath: args[1])
func note(_ text: String) { FileHandle.standardError.write((text + "\n").data(using: .utf8)!) }

do {
    let gpu = try Gpu()
    switch args[2] {
    case "decode":
        let bench = try DecodeBench(gpu: gpu, folder: data.appendingPathComponent("decode"))
        for r in try bench.run(frames: args.count > 3 ? Int(args[3])! : 50, progress: note) { print(jsonLine(r)) }
    case "cache":
        let bench = try CacheBench(gpu: gpu, folder: data.appendingPathComponent("cache"))
        let dump = args.count > 4 ? URL(fileURLWithPath: args[4]) : nil
        for r in try bench.run(repeats: args.count > 3 ? Int(args[3])! : 5, dump: dump, progress: note) { print(jsonLine(r)) }
    case "lookups":
        let bench = try CacheBench(gpu: gpu, folder: data.appendingPathComponent("cache"))
        for r in try bench.compareLookups(with: URL(fileURLWithPath: args[3])) { print(jsonLine(r)) }
    default:
        print("unknown mode " + args[2])
        exit(1)
    }
} catch {
    note("failed: \(error)")
    exit(1)
}
