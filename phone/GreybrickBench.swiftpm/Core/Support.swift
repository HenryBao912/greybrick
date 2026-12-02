// Shared helpers of the phone benchmark. No AppKit and no UIKit here: the same files are compiled into the
// iOS app (App/BenchApp.swift) and into the Mac command-line program (phone/mac/main.swift).
import Foundation
import Metal

public typealias Record = [String: Any]

public struct BenchError: Error, CustomStringConvertible {
    public let description: String
    public init(_ text: String) { description = text }
}

/// One record as one JSON line, keys sorted, the form of results/runs.jsonl.
public func jsonLine(_ record: Record) -> String {
    let data = try! JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
    return String(data: data, encoding: .utf8)!
}

public func median(_ v: [Double]) -> Double { let s = v.sorted(); return s[s.count / 2] }
public func mean(_ v: [Double]) -> Double { return v.reduce(0, +) / Double(max(v.count, 1)) }

/// The thermal state the system reports. A phone slows its GPU down when this is "serious" or "critical",
/// so every record keeps the state before and after its run.
public func thermalName() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

/// The hardware model, for example "iPhone18,2" on a phone or "Mac17,12" on a Mac.
public func machineName() -> String {
    for key in ["hw.model", "hw.machine"] {
        var size = 0
        sysctlbyname(key, nil, &size, nil, 0)
        if size > 0 {
            var chars = [CChar](repeating: 0, count: size)
            sysctlbyname(key, &chars, &size, nil, 0)
            let name = String(cString: chars)
            if key == "hw.model" && !name.contains(",") { continue }     // on iOS hw.model is a board name; hw.machine is the model
            return name
        }
    }
    return "unknown"
}

/// Fields that every record carries: where and when it was measured.
public func environment(_ device: MTLDevice) -> Record {
    let f = DateFormatter()
    f.locale = Locale(identifier: "en_US_POSIX")
    f.dateFormat = "yyyy-MM-dd HH:mm:ss"
    return ["time": f.string(from: Date()), "machine": machineName(), "os": ProcessInfo.processInfo.operatingSystemVersionString,
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled, "gpu": device.name]
}

public func readFile(_ url: URL) throws -> Data {
    do { return try Data(contentsOf: url) } catch { throw BenchError("cannot read " + url.path) }
}

public func readJSON(_ url: URL) throws -> [String: Any] {
    guard let o = try JSONSerialization.jsonObject(with: readFile(url)) as? [String: Any] else { throw BenchError("not a JSON object: " + url.path) }
    return o
}

/// The Metal device, its queue and the few texture helpers both benchmarks use.
public final class Gpu {
    public let device: MTLDevice
    public let queue: MTLCommandQueue

    public init() throws {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { throw BenchError("no Metal device") }
        device = d
        queue = q
    }

    public func library(_ source: String, _ macros: [String: NSObject]) throws -> MTLLibrary {
        let options = MTLCompileOptions()
        options.preprocessorMacros = macros
        return try device.makeLibrary(source: source, options: options)
    }

    public func texture(_ format: MTLPixelFormat, _ w: Int, _ h: Int, _ data: Data?, _ bytesPerTexel: Int, target: Bool = false) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
        d.usage = target ? [.renderTarget, .shaderRead] : [.shaderRead]
        d.storageMode = .shared                              // so results can be read back directly
        let t = device.makeTexture(descriptor: d)!
        if let data = data {
            data.withUnsafeBytes { t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: w * bytesPerTexel) }
        }
        return t
    }

    /// One ASTC texture from astcenc's .astc files, one file per mip level.
    /// .astc file = 16-byte header, then 16-byte blocks in row order.
    public func astc(_ block: String, _ size: Int, _ levels: [Data]) throws -> MTLTexture {
        let formats: [String: MTLPixelFormat] = ["4x4": .astc_4x4_ldr, "5x5": .astc_5x5_ldr, "6x6": .astc_6x6_ldr,
                                                 "8x8": .astc_8x8_ldr, "10x10": .astc_10x10_ldr, "12x12": .astc_12x12_ldr]
        guard let format = formats[block], let n = Int(block.split(separator: "x")[0]) else { throw BenchError("unknown ASTC block " + block) }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size, height: size, mipmapped: levels.count > 1)
        guard let t = device.makeTexture(descriptor: d) else { throw BenchError("this GPU has no ASTC " + block) }
        for (level, file) in levels.enumerated() {
            let s = max(1, size >> level)
            let data = file.dropFirst(16)
            data.withUnsafeBytes { raw in
                t.replace(region: MTLRegionMake2D(0, 0, s, s), mipmapLevel: level, slice: 0, withBytes: raw.baseAddress!,
                          bytesPerRow: ((s + n - 1) / n) * 16, bytesPerImage: 0)
            }
        }
        return t
    }

    public func buffer(_ data: Data) -> MTLBuffer {
        return data.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: data.count, options: .storageModeShared)! }
    }

    /// Two 8-bit targets read back as (H, W, 8) bytes: channels 0 to 3 from a, 4 to 7 from b.
    public func readPair(_ a: MTLTexture, _ b: MTLTexture) -> [UInt8] {
        let w = a.width, h = a.height
        var ra = [UInt8](repeating: 0, count: w * h * 4), rb = ra
        let region = MTLRegionMake2D(0, 0, w, h)
        a.getBytes(&ra, bytesPerRow: w * 4, from: region, mipmapLevel: 0)
        b.getBytes(&rb, bytesPerRow: w * 4, from: region, mipmapLevel: 0)
        var out = [UInt8](repeating: 0, count: w * h * 8)
        out.withUnsafeMutableBufferPointer { o in
            for i in 0..<(w * h) {
                for k in 0..<4 { o[i * 8 + k] = ra[i * 4 + k]; o[i * 8 + 4 + k] = rb[i * 4 + k] }
            }
        }
        return out
    }
}

/// Wait for a command buffer and return its time on the GPU in milliseconds. Throws if the GPU gave up
/// (a phone stops a command buffer that runs for too long).
public func finish(_ cb: MTLCommandBuffer) throws -> Double {
    cb.commit()
    cb.waitUntilCompleted()
    if cb.status == .error { throw BenchError("the GPU stopped a command buffer: " + (cb.error?.localizedDescription ?? "no reason given")) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
}
