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

    private var loadPass: LoadPass?
    /// The load pass of the loaded state (see below), made and sized once per device.
    public func load() throws -> LoadPass {
        if let l = loadPass { return l }
        let l = try LoadPass(gpu: self)
        loadPass = l
        return l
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
/// With `after` set, one load pass (see LoadPass) runs first, in its own command buffer, and is not timed.
public func finish(_ cb: MTLCommandBuffer, after load: LoadPass? = nil) throws -> Double {
    load?.run()
    cb.commit()
    cb.waitUntilCompleted()
    if cb.status == .error { throw BenchError("the GPU stopped a command buffer: " + (cb.error?.localizedDescription ?? "no reason given")) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
}

// The two states every pass is timed in.
//
// A GPU sets its clock by how busy it is. A light pass (three ASTC samples per pixel, or the sampling pass of the
// texel cache) does not make it busy, so the time of a light pass depends on what ran before it: on the Mac the same
// ASTC pass reads 0.074 ms right after a heavy pass and 0.15 to 0.35 ms by itself. A decoder pass is heavy and always
// runs at the full clock. A ratio of the two is only fair when both are at the same clock.
//
//   alone    the pass by itself, frame after frame, after a pause that lets the GPU go idle.
//            This is the state of a program that does nothing else.
//   loaded   one load pass runs immediately before every timed frame (and every warm-up frame).
//            This is the state of a game, where the rest of the frame keeps the GPU busy.
//
// The load pass is arithmetic only (no texture, no buffer but its own constant), drawn to its own target, and its
// time is not counted: only the command buffer of the pass under test is timed. Its amount of work is set on each
// device so that it takes about `targetMs` there, so the loaded state costs the same wall time on a phone as on a Mac.

let loadShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct LoadOut { float4 pos [[position]]; };
struct LoadConst { int iterations; };

vertex LoadOut vload(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    LoadOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

// `iterations` rounds of arithmetic per pixel. The count comes from a buffer, so one compiled shader serves every device.
fragment float4 fload(LoadOut in [[stage_in]], constant LoadConst& c [[buffer(0)]]) {
    float a = in.pos.x * (1.0 / 1024.0), b = in.pos.y * (1.0 / 1024.0);
    for (int i = 0; i < c.iterations; i++) {
        a = fract(a * 1.7 + b * 0.3 + 0.11);
        b = fract(b * 1.3 + a * 0.7 + 0.37);
    }
    return float4(a, b, 0.0, 1.0);
}
"""

public final class LoadPass {
    public static let side = 1024                             // the load pass draws side x side pixels
    // 2 ms: chosen on the Mac with `phone_bench DATA loadtest`. With a load of 1, 2, 4 or 8 ms the ASTC pass read
    // 0.074 to 0.076 ms in 5 of 5 repeats; with 0.5 ms in 2 of 5 (the others 0.087 to 0.121 ms). 2 ms is twice
    // the smallest size that passed.
    public static var defaultTargetMs = 2.0
    let gpu: Gpu
    let pipeline: MTLRenderPipelineState
    let target: MTLTexture
    let constant: MTLBuffer
    public private(set) var iterations = 64
    public private(set) var measuredMs = 0.0
    public let targetMs: Double

    /// Compiles the pass and sets its work so that it takes about `targetMs` on this device.
    public init(gpu: Gpu, targetMs: Double = LoadPass.defaultTargetMs) throws {
        self.gpu = gpu
        self.targetMs = targetMs
        let library = try gpu.device.makeLibrary(source: loadShaderSource, options: nil)
        let pd = MTLRenderPipelineDescriptor()
        pd.vertexFunction = library.makeFunction(name: "vload")
        pd.fragmentFunction = library.makeFunction(name: "fload")
        pd.colorAttachments[0].pixelFormat = .rgba8Unorm
        pipeline = try gpu.device.makeRenderPipelineState(descriptor: pd)
        target = gpu.texture(.rgba8Unorm, LoadPass.side, LoadPass.side, nil, 4, target: true)
        constant = gpu.device.makeBuffer(length: 16, options: .storageModeShared)!
        // Three rounds: measure, then scale the count in proportion. The first rounds also bring the GPU to its full clock.
        for _ in 0..<3 {
            set(iterations)
            let t = try measure()
            iterations = max(1, min(1_000_000, Int((Double(iterations) * targetMs / max(t, 1e-4)).rounded())))
        }
        set(iterations)
        measuredMs = try measure()
    }

    func set(_ n: Int) { constant.contents().storeBytes(of: Int32(n), as: Int32.self) }

    func encode() -> MTLCommandBuffer {
        let cb = gpu.queue.makeCommandBuffer()!
        let rp = MTLRenderPassDescriptor()
        rp.colorAttachments[0].texture = target
        rp.colorAttachments[0].loadAction = .dontCare
        rp.colorAttachments[0].storeAction = .store
        let enc = cb.makeRenderCommandEncoder(descriptor: rp)!
        enc.setRenderPipelineState(pipeline)
        enc.setFragmentBuffer(constant, offset: 0, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        return cb
    }

    /// The median time of the load pass itself, after a few frames of it.
    func measure() throws -> Double {
        for _ in 0..<8 { _ = try finish(encode()) }
        var times: [Double] = []
        for _ in 0..<9 { times.append(try finish(encode())) }
        return median(times)
    }

    /// One load pass, run to its end. The caller has its own command buffer encoded already and commits it at once,
    /// so the GPU is idle only for the few microseconds between the two. The wait is necessary: when both are
    /// committed together the GPU works on them at the same time, and the GPU time of the second then includes the first
    /// (measured on the Mac: a 1.43 ms pass read 5.32 ms behind a 4 ms load).
    public func run() {
        let cb = encode()
        cb.commit()
        cb.waitUntilCompleted()
    }

    /// What a record keeps about the load.
    public var info: Record {
        return ["pixels": LoadPass.side * LoadPass.side, "iterations_per_pixel": iterations, "target_ms": targetMs, "measured_ms": measuredMs]
    }
}

/// The pause before a pass is timed alone: long enough for the GPU to leave the busy state of the pass before it.
public var idlePauseSeconds = 0.5
public func idlePause() { Thread.sleep(forTimeInterval: idlePauseSeconds) }

/// The words every record carries about the two states.
public let statesNote = "alone = the pass by itself after a pause; loaded = one untimed load pass runs before every frame, so the GPU is at the clock of a busy frame. Fields that end in _loaded are the loaded state; the others are the alone state."
