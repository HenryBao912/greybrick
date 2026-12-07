// Stage 3 on a phone (P22): the mip chain decoders of the headline recipe and of v2, with the shader of
// shader/v2_bench.swift. One shader code reads both recipes: v2 has two layers of grids and a second decoder for
// mip levels 2 and smaller; the headline recipe is one layer and one decoder.
//
// Scenes (the lookups are computed in the shader, so the app carries no lookup files):
//   full0   one decode per pixel: every texel of mip level 0, 2048x2048. The work of filling a texel cache.
//   wall    1920x1080, every pixel between level 0 and level 1, trilinear: 8 decodes per pixel, all near decoder
//   wall12  1920x1080, every pixel between level 1 and level 2, trilinear: 4 decodes with each decoder of v2
// Then ASTC: three hardware-decoded textures (level 0, 2048x2048), bilinear, as in DecodeBench.
// Every pass in both states, alone and loaded (Core/Support.swift).
//
// Data folder (written by scripts/v2_shader_bench.py phone), meta.json lists the recipes:
//   <recipe>/latents<L>_first.r16, latents<L>_rest.r32   the latent grids of layer L
//   <recipe>/near.f16, far.f16                            the two decoders (the same weights twice for one decoder)
//   <recipe>/ref_<scene>.u8                               the PyTorch result, every rows_step-th row
import Foundation
import Metal

let chainShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct VOut { float4 pos [[position]]; };
struct FOut { float4 a [[color(0)]]; float4 b [[color(1)]]; };
struct Out8 { float v[8]; };
struct Grids { int size0; int n_levels; int rest_width; int frame; int gsize0[8]; int goff0[8]; int gsize1[8]; int goff1[8]; };

vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

static inline float tri(float t) { return 2.0 * fabs(2.0 * (t - floor(t)) - 1.0) - 1.0; }
static inline REAL4 hard_gelu4(REAL4 x) { return x * clamp(x / 3.0 + 0.5, 0.0, 1.0); }
static inline int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

// FINE (P30, v3): the first pair of levels with a finer grid, 99 for none. q = 2c, twice the cell side in texels.
template <int SHIFT, int CH, int BITS, int LOW, int BLEND, int AT, int FINE>
static inline void layer(int2 t, int k, texture2d<ushort> first, texture2d<uint> rest, int rest_width,
                         constant int* gsize, constant int* goff, thread float* xs) {
    int j = k >> 1;
    int q = (k & 1) ? (1 << SHIFT) : (1 << (SHIFT + 1));
    if (j >= FINE) q >>= 1;
    int gw = gsize[j];
    int nx = 4 * t.x + 2 - q, ny = 4 * t.y + 2 - q;
    int x0 = floor_div(nx, 2 * q), y0 = floor_div(ny, 2 * q);
    int xa = min(max(x0, 0), gw - 1), xb = min(max(x0 + 1, 0), gw - 1);
    int ya = min(max(y0, 0), gw - 1), yb = min(max(y0 + 1, 0), gw - 1);
    int2 corner[4] = { int2(xa, ya), int2(xb, ya), int2(xa, yb), int2(xb, yb) };
    float v[4][CH];
    for (int i = 0; i < 4; i++) {
        uint code;
        int b;
        if (j == 0) {
            code = uint(first.read(uint2(corner[i])).r);
            b = BITS;
        } else {
            int idx = goff[j] + corner[i].y * gw + corner[i].x;
            code = rest.read(uint2(idx % rest_width, idx / rest_width)).r;
            b = LOW;
        }
        float scale = 1.0 / float((1 << b) - 1);
        for (int ch = 0; ch < CH; ch++) v[i][ch] = float((code >> uint(ch * b)) & uint((1 << b) - 1)) * scale;
    }
    if (BLEND) {
        float fx = float(nx - x0 * 2 * q) / float(2 * q), fy = float(ny - y0 * 2 * q) / float(2 * q);
        for (int ch = 0; ch < CH; ch++)
            xs[AT + ch] = (v[0][ch] * (1 - fx) + v[1][ch] * fx) * (1 - fy) + (v[2][ch] * (1 - fx) + v[3][ch] * fx) * fy;
    } else {
        for (int i = 0; i < 4; i++)
            for (int ch = 0; ch < CH; ch++) xs[AT + i * CH + ch] = v[i][ch];
    }
}

template <int NI, int NO, int ACT>
static inline void dense(const device REAL* w, const device REAL4* w4, int base, thread const REAL4* x, thread REAL4* y) {
    for (int j4 = 0; j4 < NO / 4; j4++) {
        REAL4 s = REAL4(w[base + NO * NI + 4 * j4], w[base + NO * NI + 4 * j4 + 1], w[base + NO * NI + 4 * j4 + 2], w[base + NO * NI + 4 * j4 + 3]);
        for (int n = 0; n < 4; n++) {
            REAL d = 0;
            for (int i = 0; i < NI / 4; i++) d += dot(w4[base / 4 + (4 * j4 + n) * (NI / 4) + i], x[i]);
            s[n] += d;
        }
        y[j4] = ACT ? hard_gelu4(s) : s;
    }
}

template <int A, int B, int C>
static inline void mlp(const device REAL* w, const device REAL4* w4, thread const REAL4* x, thread REAL4* o) {
    REAL4 h1[A / 4], h2[B / 4];
    dense<IN, A, 1>(w, w4, 0, x, h1);
    dense<A, B, 1>(w, w4, A * IN + A, h1, h2);
    if (C > 0) {
        REAL4 h3[C > 0 ? C / 4 : 1];
        dense<B, C, 1>(w, w4, A * IN + A + B * A + B, h2, h3);
        dense<C, 8, 0>(w, w4, A * IN + A + B * A + B + C * B + C, h3, o);
    } else {
        dense<B, 8, 0>(w, w4, A * IN + A + B * A + B, h2, o);
    }
}

static Out8 decode(int2 t, int k, texture2d<ushort> f0, texture2d<uint> r0, texture2d<ushort> f1, texture2d<uint> r1,
                   constant Grids& g, const device REAL* wn, const device REAL4* wn4, const device REAL* wf, const device REAL4* wf4) {
    float xs[IN];
    for (int i = 0; i < IN; i++) xs[i] = 0.0;
    layer<L0_SHIFT, L0_CH, L0_BITS, L0_LOW, L0_BLEND, 0, L0_FINE>(t, k, f0, r0, g.rest_width, g.gsize0, g.goff0, xs);
#if NL > 1
    layer<L1_SHIFT, L1_CH, L1_BITS, L1_LOW, L1_BLEND, L1_AT, L1_FINE>(t, k, f1, r1, g.rest_width, g.gsize1, g.goff1, xs);
#endif
    float period = 8.0;
    for (int s = 0; s < 3; s++) {
        float tx = float(t.x) / period, ty = float(t.y) / period;
        xs[LAT + 4 * s] = tri(tx); xs[LAT + 4 * s + 1] = tri(tx + 0.25);
        xs[LAT + 4 * s + 2] = tri(ty); xs[LAT + 4 * s + 3] = tri(ty + 0.25);
        period *= 0.5;
    }
    xs[LAT + 12 + k] = 1.0;
    REAL4 x[IN / 4];
    for (int i = 0; i < IN / 4; i++) x[i] = REAL4(xs[4 * i], xs[4 * i + 1], xs[4 * i + 2], xs[4 * i + 3]);
    bool far = k >= FAR;
    REAL4 o[2];
#if SAME_SHAPE
    mlp<H1, H2, H3>(far ? wf : wn, far ? wf4 : wn4, x, o);
#else
    if (far) mlp<HF1, HF2, HF3>(wf, wf4, x, o);
    else mlp<H1, H2, H3>(wn, wn4, x, o);
#endif
    Out8 r;
    for (int n = 0; n < 8; n++) r.v[n] = floor(saturate(float(o[n >> 2][n & 3])) * 255.0 + 0.5) / 255.0;
    return r;
}

// The wall scenes: pixel (x, y) looks at u = (x + 0.5) * SCALE, v = (y + 0.5) * SCALE level-0 texels, level LOD.
fragment FOut fwall(VOut in [[stage_in]], texture2d<ushort> f0 [[texture(1)]], texture2d<uint> r0 [[texture(2)]],
                    texture2d<ushort> f1 [[texture(3)]], texture2d<uint> r1 [[texture(4)]],
                    const device REAL* wn [[buffer(0)]], const device REAL4* wn4 [[buffer(1)]], constant Grids& g [[buffer(2)]],
                    const device REAL* wf [[buffer(3)]], const device REAL4* wf4 [[buffer(4)]]) {
    float2 uv = in.pos.xy * float(SCALE);
    float lod = clamp(float(LOD), 0.0f, float(g.n_levels - 1));
    int lo = int(floor(lod));
    float frac = lod - float(lo);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < 2; s++) {
        float wl = s == 0 ? 1.0 - frac : frac;
        if (wl == 0.0) continue;
        int k = min(lo + s, g.n_levels - 1), size = g.size0 >> k;
        float fx = uv.x / float(1 << k) - 0.5, fy = uv.y / float(1 << k) - 0.5;
        float x0 = floor(fx), y0 = floor(fy), ax = fx - x0, ay = fy - y0;
        for (int c = 0; c < 4; c++) {
            int tx = ((int(x0) + (c & 1)) % size + size) % size, ty = ((int(y0) + (c >> 1)) % size + size) % size;
            float wt = wl * ((c & 1) ? ax : 1.0 - ax) * ((c >> 1) ? ay : 1.0 - ay);
            Out8 o = decode(int2(tx, ty), k, f0, r0, f1, r1, g, wn, wn4, wf, wf4);
            for (int n = 0; n < 8; n++) acc[n] += wt * o.v[n];
        }
    }
    FOut r;
    r.a = float4(acc[0], acc[1], acc[2], acc[3]);
    r.b = float4(acc[4], acc[5], acc[6], acc[7]);
    return r;
}

fragment FOut ffull(VOut in [[stage_in]], texture2d<ushort> f0 [[texture(1)]], texture2d<uint> r0 [[texture(2)]],
                    texture2d<ushort> f1 [[texture(3)]], texture2d<uint> r1 [[texture(4)]],
                    const device REAL* wn [[buffer(0)]], const device REAL4* wn4 [[buffer(1)]], constant Grids& g [[buffer(2)]],
                    const device REAL* wf [[buffer(3)]], const device REAL4* wf4 [[buffer(4)]]) {
    Out8 o = decode(int2(in.pos.xy), 0, f0, r0, f1, r1, g, wn, wn4, wf, wf4);
    FOut r;
    r.a = float4(o.v[0], o.v[1], o.v[2], o.v[3]);
    r.b = float4(o.v[4], o.v[5], o.v[6], o.v[7]);
    return r;
}

// Baseline: three ASTC textures, decoded and filtered by the hardware, at level 0.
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

public final class ChainBench {
    let gpu: Gpu
    let folder: URL
    let meta: [String: Any]

    public init(gpu: Gpu, folder: URL) throws {
        self.gpu = gpu
        self.folder = folder
        meta = try readJSON(folder.appendingPathComponent("meta.json"))
    }

    struct Scene { let name: String; let width: Int; let height: Int; let fragment: String; let scale: Double; let lod: Double; let decodes: Int }

    func scenes(_ size: Int, _ w: Int, _ h: Int) -> [Scene] {
        return [Scene(name: "full0", width: size, height: size, fragment: "ffull", scale: 1, lod: 0, decodes: 1),
                Scene(name: "wall", width: w, height: h, fragment: "fwall", scale: 1, lod: 0.5, decodes: 8),
                Scene(name: "wall12", width: w, height: h, fragment: "fwall", scale: 2, lod: 1.5, decodes: 8)]
    }

    func pipeline(_ fragment: String, _ macros: [String: NSObject]) throws -> MTLRenderPipelineState {
        let library = try gpu.library(chainShaderSource, macros)
        let pd = MTLRenderPipelineDescriptor()
        pd.vertexFunction = library.makeFunction(name: "vmain")
        pd.fragmentFunction = library.makeFunction(name: fragment)
        pd.colorAttachments[0].pixelFormat = .rgba8Unorm
        pd.colorAttachments[1].pixelFormat = .rgba8Unorm
        return try gpu.device.makeRenderPipelineState(descriptor: pd)
    }

    /// 10 warm-up frames, then `frames` timed ones; sorted times in ms. load nil: alone after a pause; load set: loaded.
    func time(_ pipeline: MTLRenderPipelineState, _ targets: (MTLTexture, MTLTexture), _ textures: [Int: MTLTexture],
              _ buffers: [Int: MTLBuffer], _ frames: Int, load: LoadPass? = nil) throws -> [Double] {
        if load == nil { idlePause() }
        func frame() throws -> Double {
            let cb = gpu.queue.makeCommandBuffer()!
            let rp = MTLRenderPassDescriptor()
            for (i, t) in [targets.0, targets.1].enumerated() {
                rp.colorAttachments[i].texture = t
                rp.colorAttachments[i].loadAction = .dontCare
                rp.colorAttachments[i].storeAction = .store
            }
            let enc = cb.makeRenderCommandEncoder(descriptor: rp)!
            enc.setRenderPipelineState(pipeline)
            for (i, t) in textures { enc.setFragmentTexture(t, index: i) }
            for (i, b) in buffers { enc.setFragmentBuffer(b, offset: 0, index: i) }
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
            return try finish(cb, after: load)
        }
        for _ in 0..<10 { _ = try frame() }
        var times: [Double] = []
        for _ in 0..<frames { times.append(try frame()) }
        return times.sorted()
    }

    /// The image against the PyTorch result, on every rows_step-th row (the rows the reference holds).
    func check(_ targets: (MTLTexture, MTLTexture), _ reference: Data, _ rowsStep: Int) -> Record {
        let image = gpu.readPair(targets.0, targets.1)
        let w = targets.0.width, h = targets.0.height, rowBytes = w * 8
        var equal = 0, within1 = 0, largest = 0, total = 0
        reference.withUnsafeBytes { (ref: UnsafeRawBufferPointer) in
            image.withUnsafeBufferPointer { img in
                var r = 0
                for y in stride(from: 0, to: h, by: rowsStep) {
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
                "max_diff_to_torch": largest, "values_checked": total, "reference_rows": "every \(rowsStep)th row"]
    }

    public func run(frames: Int = 30, real: String = "half", progress: (String) -> Void = { _ in }) throws -> [Record] {
        var records: [Record] = []
        let load = try gpu.load()
        let w = meta["width"] as! Int, h = meta["height"] as! Int, rowsStep = meta["rows_step"] as! Int
        let material = meta["material"] as! String
        func both(_ p: MTLRenderPipelineState, _ targets: (MTLTexture, MTLTexture), _ tex: [Int: MTLTexture], _ buf: [Int: MTLBuffer], pixels: Int) throws -> Record {
            let alone = try time(p, targets, tex, buf, frames)
            let loaded = try time(p, targets, tex, buf, frames, load: load)
            return ["frames": frames, "pixels_per_frame": pixels,
                    "gpu_ms_per_frame": median(alone), "gpu_ms_min": alone.first!, "gpu_ms_max": alone.last!,
                    "frames_loaded": frames, "gpu_ms_per_frame_loaded": median(loaded), "gpu_ms_min_loaded": loaded.first!,
                    "gpu_ms_max_loaded": loaded.last!, "load_pass": load.info, "idle_pause_s": idlePauseSeconds, "states": statesNote]
        }
        for recipe in meta["recipes"] as! [[String: Any]] {
            let label = recipe["label"] as! String
            let dir = folder.appendingPathComponent(recipe["folder"] as! String)
            let m = try readJSON(dir.appendingPathComponent("meta.json"))
            let size = m["size"] as! Int, layers = m["layers"] as! [[String: Any]], hidden = m["hidden"] as! [Int]
            let hiddenFar = m["hidden_far"] as? [Int] ?? hidden
            var g = [Int32](repeating: 0, count: 36)                         // the Grids struct of the shader
            g[0] = Int32(size); g[1] = Int32(m["n_levels"] as! Int); g[2] = Int32(m["rest_width"] as! Int)
            var textures: [Int: MTLTexture] = [:]
            for li in 0..<2 {
                let l = layers[min(li, layers.count - 1)]                     // one layer: slots 3 and 4 repeat layer 0 (unused)
                let gs = l["gsize"] as! [Int], go = l["goff"] as! [Int]
                for i in 0..<gs.count { g[4 + 16 * li + i] = Int32(gs[i]); g[12 + 16 * li + i] = Int32(go[i]) }
                let n = min(li, layers.count - 1), restWidth = m["rest_width"] as! Int
                let rest = try readFile(dir.appendingPathComponent("latents\(n)_rest.r32"))
                textures[1 + 2 * li] = gpu.texture(.r16Uint, gs[0], gs[0], try readFile(dir.appendingPathComponent("latents\(n)_first.r16")), 2)
                textures[2 + 2 * li] = gpu.texture(.r32Uint, restWidth, rest.count / 4 / restWidth, rest, 4)
            }
            let grids = gpu.device.makeBuffer(bytes: g, length: g.count * 4, options: .storageModeShared)!
            let near = gpu.buffer(try readFile(dir.appendingPathComponent("near.f16")))
            let far = gpu.buffer(try readFile(dir.appendingPathComponent("far.f16")))
            let buffers: [Int: MTLBuffer] = [0: near, 1: near, 2: grids, 3: far, 4: far]
            var macros: [String: NSObject] = ["REAL": real as NSString, "REAL4": (real + "4") as NSString,
                                              "IN": NSNumber(value: m["in_dim"] as! Int), "LAT": NSNumber(value: m["latent_inputs"] as! Int),
                                              "NL": NSNumber(value: layers.count), "FAR": NSNumber(value: m["far_from"] as! Int),
                                              "H1": NSNumber(value: hidden[0]), "H2": NSNumber(value: hidden[1]),
                                              "H3": NSNumber(value: hidden.count > 2 ? hidden[2] : 0),
                                              "HF1": NSNumber(value: hiddenFar[0]), "HF2": NSNumber(value: hiddenFar[1]),
                                              "HF3": NSNumber(value: hiddenFar.count > 2 ? hiddenFar[2] : 0),
                                              "SAME_SHAPE": NSNumber(value: hidden == hiddenFar ? 1 : 0)]
            for (i, l) in layers.enumerated() {
                for key in ["shift", "ch", "bits", "low", "blend", "at"] { macros["L\(i)_" + key.uppercased()] = NSNumber(value: l[key] as! Int) }
                macros["L\(i)_FINE"] = NSNumber(value: l["fine"] as? Int ?? 99)
            }
            for s in scenes(size, w, h) {
                progress("v2 stage: \(label), \(s.name)")
                var mm = macros
                mm["SCALE"] = NSNumber(value: s.scale); mm["LOD"] = NSNumber(value: s.lod)
                let p = try pipeline(s.fragment, mm)
                let targets = (gpu.texture(.rgba8Unorm, s.width, s.height, nil, 4, target: true), gpu.texture(.rgba8Unorm, s.width, s.height, nil, 4, target: true))
                let before = thermalName()
                var rec: Record = ["method": "ours", "name": "phone_chain_\(label)_\(s.name)_\(real)", "recipe": label, "scene": s.name,
                                   "material": material, "resolution": size, "device": "Metal fragment shader, " + gpu.device.name,
                                   "decodes_per_pixel": s.decodes, "hidden": hidden, "hidden_far": hiddenFar, "layers": layers.count,
                                   "far_from": m["far_from"] as! Int, "mlp_madds": m["mlp_madds"] as! Int,
                                   "mip": s.name == "full0" ? "level 0, one decode per texel, \(size)x\(size)" :
                                       "full chain, trilinear, every pixel at level \(s.lod), \(s.width)x\(s.height)"]
                rec.merge(try both(p, targets, textures, buffers, pixels: s.width * s.height)) { $1 }
                rec.merge(check(targets, try readFile(dir.appendingPathComponent("ref_\(s.name).u8")), rowsStep)) { $1 }
                rec["thermal_before"] = before; rec["thermal_after"] = thermalName()
                rec.merge(environment(gpu.device)) { $1 }
                records.append(rec)
            }
        }
        progress("v2 stage: ASTC in hardware")
        var astc: [Int: MTLTexture] = [:], blocks: [String] = []
        let size = meta["astc_size"] as! Int
        for (i, entry) in (meta["astc"] as! [[String: String]]).enumerated() {
            astc[i] = try gpu.astc(entry["block"]!, size, [try readFile(folder.appendingPathComponent(entry["file"]!))])
            blocks.append(entry["block"]!)
        }
        let p = try pipeline("fastc", ["REAL": "half" as NSString, "REAL4": "half4" as NSString, "IN": NSNumber(value: 4), "LAT": NSNumber(value: 0),
                                       "NL": NSNumber(value: 1), "FAR": NSNumber(value: 99), "H1": NSNumber(value: 4), "H2": NSNumber(value: 4),
                                       "H3": NSNumber(value: 0), "SCALE": NSNumber(value: 1), "LOD": NSNumber(value: 0),
                                       "L0_SHIFT": NSNumber(value: 1), "L0_CH": NSNumber(value: 1), "L0_BITS": NSNumber(value: 2),
                                       "L0_LOW": NSNumber(value: 4), "L0_BLEND": NSNumber(value: 0), "L0_AT": NSNumber(value: 0),
                                       "L0_FINE": NSNumber(value: 99), "SAME_SHAPE": NSNumber(value: 1)])
        let targets = (gpu.texture(.rgba8Unorm, size, size, nil, 4, target: true), gpu.texture(.rgba8Unorm, size, size, nil, 4, target: true))
        let before = thermalName()
        var rec: Record = ["method": "astc_shader", "name": "phone_chain_astc_full0_hardware", "scene": "full0", "material": material,
                           "resolution": size, "astc_blocks": blocks, "device": "Metal fragment shader, " + gpu.device.name,
                           "decodes_per_pixel": 0, "mip": "level 0, three ASTC textures, bilinear, \(size)x\(size)"]
        rec.merge(try both(p, targets, astc, [:], pixels: size * size)) { $1 }
        rec["thermal_before"] = before; rec["thermal_after"] = thermalName()
        rec.merge(environment(gpu.device)) { $1 }
        records.append(rec)
        return records
    }
}
