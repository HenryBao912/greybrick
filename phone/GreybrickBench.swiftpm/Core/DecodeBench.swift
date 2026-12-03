// Stage 1 on a phone: the cost of one decode. The same measurement as shader/decode_bench.swift (P12.4):
// a full-screen pass over 2048x2048 pixels, one decode per pixel (TAPS 1) or four (TAPS 4, the cost of a
// bilinear sample), against three hardware-decoded ASTC textures. Time = the GPU's own start and end time of
// the frame's command buffer. The shader source is the 4-wide version of that file; REAL is half or float.
//
// Data folder (written by scripts/phone_export.py), see its meta.json:
//   <set>/latents.r16            8 latents of 2 bits per latent texel
//   <set>/<name>.f16             the weights of one decoder as 16-bit floats
//   <set>/ref_<name>.u8          the PyTorch decode, every `rows_step`-th row only, to keep the app small
//   astc/<map>.astc              the ASTC baseline, level 0
import Foundation
import Metal

let decodeShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct VOut { float4 pos [[position]]; };
struct FOut { float4 a [[color(0)]]; float4 b [[color(1)]]; };
struct Out8 { float v[8]; };

// One triangle that covers the whole target.
vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

static inline float tri(float t) { return 2.0 * fabs(2.0 * (t - floor(t)) - 1.0) - 1.0; }

// The same steps as Codec.features and the MLP in ntc/model.py, for one texel, in 4-wide vectors.
// The weight buffer is bound twice: as scalars (for the biases) and as 4-vectors (for the weights).
static inline REAL4 hard_gelu4(REAL4 x) { return x * clamp(x / 3.0 + 0.5, 0.0, 1.0); }
static Out8 decode_vec(int2 texel, texture2d<ushort> lat, const device REAL* w, const device REAL4* w4) {
    REAL4 x[IN / 4];
    int gw = lat.get_width(), gh = lat.get_height();
    // Top-left of the 4 latent texels around this texel: floor((texel - 1) / 2), clamped at the edge.
    int x0 = (texel.x - 1) >> 1, y0 = (texel.y - 1) >> 1;
    int xa = clamp(x0, 0, gw - 1), xb = clamp(x0 + 1, 0, gw - 1);
    int ya = clamp(y0, 0, gh - 1), yb = clamp(y0 + 1, 0, gh - 1);
    int2 corner[4] = { int2(xa, ya), int2(xb, ya), int2(xa, yb), int2(xb, yb) };
    for (int i = 0; i < 4; i++) {
        uint code = lat.read(uint2(corner[i])).r;        // 16 bits = 8 latents of 2 bits each
        x[2 * i] = REAL4((uint4(code) >> uint4(0, 2, 4, 6)) & 3) * (1.0 / 3.0);
        x[2 * i + 1] = REAL4((uint4(code) >> uint4(8, 10, 12, 14)) & 3) * (1.0 / 3.0);
    }
    // Positional encoding: triangle waves over 8, 4 and 2 texels, in x and y, two phases each.
    float period = 8.0;
    for (int s = 0; s < 3; s++) {
        float tx = float(texel.x) / period, ty = float(texel.y) / period;
        x[8 + s] = REAL4(float4(tri(tx), tri(tx + 0.25), tri(ty), tri(ty + 0.25)));
        period *= 0.5;
    }
    const int in4 = IN / 4, hid4 = HID / 4;
    REAL4 h1[HID / 4], h2[HID / 4];
    int base = 0;                                        // offset of the current layer, in scalars
    for (int j4 = 0; j4 < hid4; j4++) {                  // four neurons at a time
        REAL4 s = REAL4(w[base + HID * IN + 4 * j4], w[base + HID * IN + 4 * j4 + 1], w[base + HID * IN + 4 * j4 + 2], w[base + HID * IN + 4 * j4 + 3]);
        for (int n = 0; n < 4; n++) {
            REAL d = 0;
            for (int i = 0; i < in4; i++) d += dot(w4[(4 * j4 + n) * in4 + i], x[i]);
            s[n] += d;
        }
        h1[j4] = hard_gelu4(s);
    }
    base += HID * IN + HID;
    for (int j4 = 0; j4 < hid4; j4++) {
        REAL4 s = REAL4(w[base + HID * HID + 4 * j4], w[base + HID * HID + 4 * j4 + 1], w[base + HID * HID + 4 * j4 + 2], w[base + HID * HID + 4 * j4 + 3]);
        for (int n = 0; n < 4; n++) {
            REAL d = 0;
            for (int i = 0; i < hid4; i++) d += dot(w4[base / 4 + (4 * j4 + n) * hid4 + i], h1[i]);
            s[n] += d;
        }
        h2[j4] = hard_gelu4(s);
    }
    base += HID * HID + HID;
    Out8 o;
    for (int j = 0; j < 8; j++) {
        REAL d = w[base + 8 * HID + j];
        for (int i = 0; i < hid4; i++) d += dot(w4[base / 4 + j * hid4 + i], h2[i]);
        o.v[j] = float(d);
    }
    return o;
}

fragment FOut fmain(VOut in [[stage_in]], texture2d<ushort> lat [[texture(0)]], const device REAL* w [[buffer(0)]],
                    const device REAL4* w4 [[buffer(1)]]) {
    int2 texel = int2(in.pos.xy);                        // pixel (x, y) shows texel (x, y)
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int size = 2 * int(lat.get_width());
    for (int t = 0; t < TAPS; t++) {                     // TAPS 4: this texel and its right, lower, lower-right neighbours
        int2 q = min(texel + int2(t & 1, t >> 1), int2(size - 1));
        Out8 o = decode_vec(q, lat, w, w4);
        for (int j = 0; j < 8; j++) acc[j] += o.v[j] * (1.0 / TAPS);
    }
    FOut r;
    r.a = saturate(float4(acc[0], acc[1], acc[2], acc[3]));
    r.b = saturate(float4(acc[4], acc[5], acc[6], acc[7]));
    return r;
}

// Baseline: what a renderer does with ASTC. Three texture fetches, decoded and filtered by the hardware.
fragment FOut fastc(VOut in [[stage_in]], texture2d<float> color [[texture(0)]], texture2d<float> normal [[texture(1)]],
                    texture2d<float> packed [[texture(2)]]) {
    constexpr sampler smp(filter::linear, address::clamp_to_edge);
    float2 uv = in.pos.xy / float2(color.get_width(), color.get_height());
    float4 c = color.sample(smp, uv), nrm = normal.sample(smp, uv), pk = packed.sample(smp, uv);
    FOut r;
    r.a = float4(c.rgb, nrm.r);
    r.b = float4(nrm.g, nrm.b, pk.g, pk.r);
    return r;
}
"""

public final class DecodeBench {
    let gpu: Gpu
    let folder: URL
    let meta: [String: Any]
    let size: Int, grid: Int, channels: Int, rowsStep: Int
    let outA: MTLTexture, outB: MTLTexture

    public init(gpu: Gpu, folder: URL) throws {
        self.gpu = gpu
        self.folder = folder
        meta = try readJSON(folder.appendingPathComponent("meta.json"))
        size = meta["size"] as! Int
        grid = meta["grid"] as! Int
        channels = meta["channels"] as! Int
        rowsStep = meta["rows_step"] as! Int
        outA = gpu.texture(.rgba8Unorm, size, size, nil, 4, target: true)
        outB = gpu.texture(.rgba8Unorm, size, size, nil, 4, target: true)
    }

    /// 10 warm-up frames (shader compile, caches, clock ramp-up), then `frames` timed ones. Sorted times in ms.
    /// load nil: the pass alone, after a pause. load set: one load pass before every frame (see Support.swift).
    func time(_ pipeline: MTLRenderPipelineState, _ textures: [MTLTexture], _ weights: MTLBuffer?, _ frames: Int, load: LoadPass? = nil) throws -> [Double] {
        if load == nil { idlePause() }
        func frame() throws -> Double {
            let cb = gpu.queue.makeCommandBuffer()!
            let rp = MTLRenderPassDescriptor()
            for (i, t) in [outA, outB].enumerated() {
                rp.colorAttachments[i].texture = t
                rp.colorAttachments[i].loadAction = .dontCare
                rp.colorAttachments[i].storeAction = .store
            }
            let enc = cb.makeRenderCommandEncoder(descriptor: rp)!
            enc.setRenderPipelineState(pipeline)
            for (i, t) in textures.enumerated() { enc.setFragmentTexture(t, index: i) }
            if let w = weights {
                enc.setFragmentBuffer(w, offset: 0, index: 0)      // read as scalars
                enc.setFragmentBuffer(w, offset: 0, index: 1)      // the same bytes, read as 4-vectors
            }
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
            return try finish(cb, after: load)
        }
        for _ in 0..<10 { _ = try frame() }
        var times: [Double] = []
        for _ in 0..<frames { times.append(try frame()) }
        return times.sorted()
    }

    func pipeline(_ fragment: String, hidden: Int, taps: Int, real: String) throws -> MTLRenderPipelineState {
        let library = try gpu.library(decodeShaderSource, ["HID": NSNumber(value: hidden), "TAPS": NSNumber(value: taps),
                                                           "IN": NSNumber(value: 4 * channels + 12),
                                                           "REAL": real as NSString, "REAL4": (real + "4") as NSString])
        let pd = MTLRenderPipelineDescriptor()
        pd.vertexFunction = library.makeFunction(name: "vmain")
        pd.fragmentFunction = library.makeFunction(name: fragment)
        pd.colorAttachments[0].pixelFormat = .rgba8Unorm
        pd.colorAttachments[1].pixelFormat = .rgba8Unorm
        return try gpu.device.makeRenderPipelineState(descriptor: pd)
    }

    /// The shader's image against the PyTorch decode, on the rows the reference holds.
    func check(_ reference: Data) -> Record {
        let image = gpu.readPair(outA, outB)
        let rowBytes = size * 8
        var equal = 0, within1 = 0, largest = 0, total = 0
        reference.withUnsafeBytes { (ref: UnsafeRawBufferPointer) in
            image.withUnsafeBufferPointer { img in
                var r = 0
                for y in stride(from: 0, to: size, by: rowsStep) {
                    for i in 0..<rowBytes {
                        let d = abs(Int(img[y * rowBytes + i]) - Int(ref[r + i]))
                        if d == 0 { equal += 1 }
                        if d <= 1 { within1 += 1 }
                        if d > largest { largest = d }
                    }
                    r += rowBytes
                    total += rowBytes
                }
            }
        }
        return ["share_equal_to_torch": Double(equal) / Double(total), "share_within_1_of_torch": Double(within1) / Double(total),
                "max_diff_to_torch": largest, "values_checked": total, "values_per_frame": size * size * 8,
                "reference_rows": "every \(rowsStep)th row"]
    }

    func astcTextures() throws -> ([MTLTexture], [String]) {
        var textures: [MTLTexture] = [], blocks: [String] = []
        for entry in meta["astc"] as! [[String: String]] {
            textures.append(try gpu.astc(entry["block"]!, size, [try readFile(folder.appendingPathComponent(entry["file"]!))]))
            blocks.append(entry["block"]!)
        }
        return (textures, blocks)
    }

    /// How the size of the load pass was chosen: the ASTC pass and the decoders of the first set (one decode per pixel),
    /// alone and loaded, `repeats` times each, for several sizes of the load. One record per size.
    public func loadTest(targets: [Double], repeats: Int = 5, frames: Int = 50, real: String = "half", progress: (String) -> Void = { _ in }) throws -> [Record] {
        let (textures, _) = try astcTextures()
        let astcPipeline = try pipeline("fastc", hidden: 4, taps: 1, real: real)
        let set = (meta["sets"] as! [[String: Any]])[0]
        let dir = folder.appendingPathComponent(set["folder"] as! String)
        let lat = gpu.texture(.r16Uint, grid, grid, try readFile(dir.appendingPathComponent("latents.r16")), 2)
        var decoders: [(String, MTLRenderPipelineState, MTLBuffer)] = []
        for dec in set["decoders"] as! [[String: Any]] {
            decoders.append((dec["label"] as! String, try pipeline("fmain", hidden: dec["hidden"] as! Int, taps: 1, real: real),
                             gpu.buffer(try readFile(dir.appendingPathComponent((dec["weights"] as! String) + (real == "half" ? ".f16" : ".f32"))))))
        }
        var records: [Record] = []
        for target in targets {
            progress("load of \(target) ms")
            let load = try LoadPass(gpu: gpu, targetMs: target)
            var rec: Record = ["name": "phone_load_test", "load_pass": load.info, "frames": frames, "repeats": repeats, "idle_pause_s": idlePauseSeconds]
            var astcAlone: [Double] = [], astcLoaded: [Double] = [], astcLoadedMin: [Double] = []
            var decAlone = [String: [Double]](), decLoaded = [String: [Double]]()
            for _ in 0..<repeats {
                astcAlone.append(median(try time(astcPipeline, textures, nil, frames)))
                let t = try time(astcPipeline, textures, nil, frames, load: load)
                astcLoaded.append(median(t)); astcLoadedMin.append(t.first!)
                for (label, p, w) in decoders {
                    decAlone[label, default: []].append(median(try time(p, [lat], w, frames)))
                    decLoaded[label, default: []].append(median(try time(p, [lat], w, frames, load: load)))
                }
            }
            rec["astc_alone_ms"] = astcAlone; rec["astc_loaded_ms"] = astcLoaded; rec["astc_loaded_min_ms"] = astcLoadedMin
            rec["decoder_alone_ms"] = decAlone; rec["decoder_loaded_ms"] = decLoaded
            rec.merge(environment(gpu.device)) { $1 }
            records.append(rec)
        }
        return records
    }

    /// Every decoder with 1 and 4 decodes per pixel, then the ASTC baseline. One record per run.
    public func run(frames: Int = 50, real: String = "half", progress: (String) -> Void = { _ in }) throws -> [Record] {
        var records: [Record] = []
        let material = meta["material"] as! String
        let load = try gpu.load()
        // Both states of one pass (see Support.swift), as the fields of a record.
        func both(_ pipeline: MTLRenderPipelineState, _ textures: [MTLTexture], _ weights: MTLBuffer?) throws -> Record {
            let alone = try time(pipeline, textures, weights, frames)
            let loaded = try time(pipeline, textures, weights, frames, load: load)
            return ["frames": frames, "pixels_per_frame": size * size,
                    "gpu_ms_per_frame": median(alone), "gpu_ms_min": alone.first!, "gpu_ms_max": alone.last!,
                    "gpu_ns_per_pixel": median(alone) * 1e6 / Double(size * size),
                    "frames_loaded": frames, "gpu_ms_per_frame_loaded": median(loaded), "gpu_ms_min_loaded": loaded.first!,
                    "gpu_ms_max_loaded": loaded.last!, "gpu_ns_per_pixel_loaded": median(loaded) * 1e6 / Double(size * size),
                    "load_pass": load.info, "idle_pause_s": idlePauseSeconds, "states": statesNote]
        }
        for set in meta["sets"] as! [[String: Any]] {
            let dir = folder.appendingPathComponent(set["folder"] as! String)
            let lat = gpu.texture(.r16Uint, grid, grid, try readFile(dir.appendingPathComponent("latents.r16")), 2)
            for dec in set["decoders"] as! [[String: Any]] {
                let label = dec["label"] as! String, hidden = dec["hidden"] as! Int
                let weights = gpu.buffer(try readFile(dir.appendingPathComponent((dec["weights"] as! String) + (real == "half" ? ".f16" : ".f32"))))
                for taps in [1, 4] {
                    progress("decode \(label), \(taps) per pixel")
                    let before = thermalName()
                    let times = try both(try pipeline("fmain", hidden: hidden, taps: taps, real: real), [lat], weights)
                    var rec: Record = ["method": "ours", "name": "phone_decode_\(label)_taps\(taps)_\(real)", "shader_variant": real == "half" ? "half" : "vec",
                                       "material": material, "resolution": size, "mip": "0 only",
                                       "device": "Metal fragment shader, " + gpu.device.name, "decodes_per_pixel": taps,
                                       "mlp_madds_per_decode": (4 * channels + 12) * hidden + hidden * hidden + hidden * 8,
                                       "folder": set["source_folder"] as! String, "thermal_before": before, "thermal_after": thermalName()]
                    rec.merge(times) { $1 }
                    if taps == 1 { rec.merge(check(try readFile(dir.appendingPathComponent(dec["reference"] as! String)))) { $1 } }
                    rec.merge(environment(gpu.device)) { $1 }
                    records.append(rec)
                }
            }
        }
        progress("ASTC in hardware")
        let (textures, blocks) = try astcTextures()
        let before = thermalName()
        let times = try both(try pipeline("fastc", hidden: 4, taps: 1, real: real), textures, nil)
        var rec: Record = ["method": "astc_shader", "name": "phone_decode_astc_taps1_hardware", "shader_variant": "hardware",
                           "material": material, "resolution": size, "mip": "0 only", "astc_blocks": blocks,
                           "device": "Metal fragment shader, " + gpu.device.name, "decodes_per_pixel": 0,
                           "thermal_before": before, "thermal_after": thermalName()]
        rec.merge(times) { $1 }
        rec.merge(environment(gpu.device)) { $1 }
        records.append(rec)
        return records
    }
}
