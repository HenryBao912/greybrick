// P22: the decoder of codec A v2 (ntc/mip_layers.py) as a Metal fragment shader, checked and timed.
// The same code also reads the headline recipe (ntc/mips.py): that is one layer of grids and one decoder. So the two
// recipes are timed with the same shader code, on the same day.
//
// Build:  swiftc -O shader/v2_bench.swift -o out/v2_bench
// Run:    out/v2_bench DATA_FOLDER full0|plane|wall|wall12 [FRAMES] [half|float]   (driven by scripts/v2_shader_bench.py)
//   full0   one decode per pixel: every texel of mip level 0 at 2048x2048, the work that fills a texel cache
//   plane   the ground plane of scripts/render_plane.py at 1920x1080, trilinear: 4 texels on each of two levels
//   wall    every pixel between level 0 and level 1, trilinear: 8 decodes per pixel, all with the near decoder
//   wall12  every pixel between level 1 and level 2, trilinear: 4 decodes with the near and 4 with the far decoder
//
// P30: it also reads v3 files: a layer can have finer grids from a pair of levels on (fine_from; a cell can then cover
// half a texel of an odd level), and the decoder of the far levels can have another size than the near one (hidden_far).
//
// What one decode does (the same steps as LayeredMipCodec.features and decode_feats):
//   for each layer of grids: the 4 latent vectors around the texel, side by side (concat) or as one bilinear blend
//   12 positional values (triangle waves), the one-hot level (only a bias per neuron in the first layer)
//   the MLP of the near levels (k < FAR) or of the far levels (k >= FAR), HardGELU, 8 outputs rounded to 8 bits
// Latents: the first grid of a layer is a 16-bit texture (ch x bits <= 16). Its smaller grids are one 32-bit texture
// of rows (ch x low bits <= 32), read by index.
import Foundation
import Metal

let shaderSource = """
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

// One layer of grids for texel t of level k. Writes its inputs to xs[AT...]: 4 x CH (concat) or CH (blend).
// FINE: the first pair of levels with a finer grid (99: none). The finer grids have LOW bits, as the others after pair 0.
template <int SHIFT, int CH, int BITS, int LOW, int BLEND, int AT, int FINE>
static inline void layer(int2 t, int k, texture2d<ushort> first, texture2d<uint> rest, int rest_width,
                         constant int* gsize, constant int* goff, thread float* xs) {
    int j = k >> 1;
    int q = (k & 1) ? (1 << SHIFT) : (1 << (SHIFT + 1));    // a cell covers c x c texels of this level, q = 2c
    if (j >= FINE) q >>= 1;                                 // a finer grid: c can be half a texel, q stays an integer
    int gw = gsize[j];
    int nx = 4 * t.x + 2 - q, ny = 4 * t.y + 2 - q;
    int x0 = floor_div(nx, 2 * q), y0 = floor_div(ny, 2 * q);  // floor((t + 0.5) / c - 0.5)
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

// One Linear layer: weights (NO x NI, row-major) then bias (NO), from scalar offset base. ACT: HardGELU after it.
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

// One decoder: hidden layers A, B and C (C = 0: two hidden layers), 8 outputs.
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
    for (int s = 0; s < 3; s++) {                         // positional encoding inside the level
        float tx = float(t.x) / period, ty = float(t.y) / period;
        xs[LAT + 4 * s] = tri(tx); xs[LAT + 4 * s + 1] = tri(tx + 0.25);
        xs[LAT + 4 * s + 2] = tri(ty); xs[LAT + 4 * s + 3] = tri(ty + 0.25);
        period *= 0.5;
    }
    xs[LAT + 12 + k] = 1.0;                               // one-hot level: in a real shader, a bias per neuron
    REAL4 x[IN / 4];
    for (int i = 0; i < IN / 4; i++) x[i] = REAL4(xs[4 * i], xs[4 * i + 1], xs[4 * i + 2], xs[4 * i + 3]);
    bool far = k >= FAR;
    REAL4 o[2];
#if SAME_SHAPE                                            // v2: both decoders have one shape, the same code with other weights
    mlp<H1, H2, H3>(far ? wf : wn, far ? wf4 : wn4, x, o);
#else                                                     // v3: the far decoder has its own shape
    if (far) mlp<HF1, HF2, HF3>(wf, wf4, x, o);
    else mlp<H1, H2, H3>(wn, wn4, x, o);
#endif
    Out8 r;
    for (int n = 0; n < 8; n++) r.v[n] = floor(saturate(float(o[n >> 2][n & 3])) * 255.0 + 0.5) / 255.0;   // an 8-bit texel
    return r;
}

// Trilinear lookup: (u, v, level, hit) per pixel; 4 texels on each of the two nearest levels, each one decoded.
fragment FOut fmain(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], texture2d<ushort> f0 [[texture(1)]],
                    texture2d<uint> r0 [[texture(2)]], texture2d<ushort> f1 [[texture(3)]], texture2d<uint> r1 [[texture(4)]],
                    const device REAL* wn [[buffer(0)]], const device REAL4* wn4 [[buffer(1)]], constant Grids& g [[buffer(2)]],
                    const device REAL* wf [[buffer(3)]], const device REAL4* wf4 [[buffer(4)]]) {
    float4 q = look.read(uint2(in.pos.xy));
    FOut r;
    r.a = float4(0); r.b = float4(0);
    if (q.w < 0.5) return r;
    float lod = clamp(q.z, 0.0, float(g.n_levels - 1));
    int lo = int(floor(lod));
    float frac = lod - float(lo);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < 2; s++) {
        float wl = s == 0 ? 1.0 - frac : frac;
        if (wl == 0.0) continue;
        int k = min(lo + s, g.n_levels - 1), size = g.size0 >> k;
        float fx = q.x / float(1 << k) - 0.5, fy = q.y / float(1 << k) - 0.5;
        float x0 = floor(fx), y0 = floor(fy), ax = fx - x0, ay = fy - y0;
        for (int c = 0; c < 4; c++) {                     // the texture repeats
            int tx = ((int(x0) + (c & 1)) % size + size) % size, ty = ((int(y0) + (c >> 1)) % size + size) % size;
            float wt = wl * ((c & 1) ? ax : 1.0 - ax) * ((c >> 1) ? ay : 1.0 - ay);
            Out8 o = decode(int2(tx, ty), k, f0, r0, f1, r1, g, wn, wn4, wf, wf4);
            for (int n = 0; n < 8; n++) acc[n] += wt * o.v[n];
        }
    }
    r.a = float4(acc[0], acc[1], acc[2], acc[3]);
    r.b = float4(acc[4], acc[5], acc[6], acc[7]);
    return r;
}

// One decode per pixel: pixel (x, y) of a target of level k's size is texel (x, y) of level k (g.frame holds k).
fragment FOut ffull(VOut in [[stage_in]], texture2d<ushort> f0 [[texture(1)]], texture2d<uint> r0 [[texture(2)]],
                    texture2d<ushort> f1 [[texture(3)]], texture2d<uint> r1 [[texture(4)]],
                    const device REAL* wn [[buffer(0)]], const device REAL4* wn4 [[buffer(1)]], constant Grids& g [[buffer(2)]],
                    const device REAL* wf [[buffer(3)]], const device REAL4* wf4 [[buffer(4)]]) {
    Out8 o = decode(int2(in.pos.xy), FULL_LEVEL, f0, r0, f1, r1, g, wn, wn4, wf, wf4);
    FOut r;
    r.a = float4(o.v[0], o.v[1], o.v[2], o.v[3]);
    r.b = float4(o.v[4], o.v[5], o.v[6], o.v[7]);
    return r;
}
"""

let args = CommandLine.arguments
guard args.count >= 3 else {
    print("usage: v2_bench DATA_FOLDER full0|plane|wall|wall12 [FRAMES] [half|float]")
    exit(1)
}
let folder = args[1], scene = args[2]
let frames = args.count > 3 ? Int(args[3])! : 50
let real = args.count > 4 ? args[4] : "half"
let full = scene.hasPrefix("full")
let fullLevel = full ? Int(scene.dropFirst(4))! : 0
func file(_ name: String) -> Data { return try! Data(contentsOf: URL(fileURLWithPath: folder + "/" + name)) }
let meta = try! JSONSerialization.jsonObject(with: file("meta.json")) as! [String: Any]
let size = meta["size"] as! Int, nLevels = meta["n_levels"] as! Int, restWidth = meta["rest_width"] as! Int
let layers = meta["layers"] as! [[String: Any]]
let hidden = meta["hidden"] as! [Int]
let hiddenFar = meta["hidden_far"] as? [Int] ?? hidden      // data folders of P22 have one shape
let width = full ? size >> fullLevel : meta["width"] as! Int
let height = full ? size >> fullLevel : meta["height"] as! Int

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let options = MTLCompileOptions()
var macros: [String: NSObject] = ["REAL": real as NSString, "REAL4": (real + "4") as NSString,
                                  "IN": NSNumber(value: meta["in_dim"] as! Int), "LAT": NSNumber(value: meta["latent_inputs"] as! Int),
                                  "NL": NSNumber(value: layers.count), "FAR": NSNumber(value: meta["far_from"] as! Int),
                                  "H1": NSNumber(value: hidden[0]), "H2": NSNumber(value: hidden[1]),
                                  "H3": NSNumber(value: hidden.count > 2 ? hidden[2] : 0), "FULL_LEVEL": NSNumber(value: fullLevel),
                                  "HF1": NSNumber(value: hiddenFar[0]), "HF2": NSNumber(value: hiddenFar[1]),
                                  "HF3": NSNumber(value: hiddenFar.count > 2 ? hiddenFar[2] : 0),
                                  "SAME_SHAPE": NSNumber(value: hidden == hiddenFar ? 1 : 0)]
for (i, l) in layers.enumerated() {
    for key in ["shift", "ch", "bits", "low", "blend", "at"] {
        macros["L\(i)_" + key.uppercased()] = NSNumber(value: l[key] as! Int)
    }
    macros["L\(i)_FINE"] = NSNumber(value: l["fine"] as? Int ?? 99)
}
options.preprocessorMacros = macros
let library: MTLLibrary
do { library = try device.makeLibrary(source: shaderSource, options: options) } catch { print("shader compile error: \(error)"); exit(1) }
let pd = MTLRenderPipelineDescriptor()
pd.vertexFunction = library.makeFunction(name: "vmain")
pd.fragmentFunction = library.makeFunction(name: full ? "ffull" : "fmain")
pd.colorAttachments[0].pixelFormat = .rgba8Unorm
pd.colorAttachments[1].pixelFormat = .rgba8Unorm
let pipeline = try! device.makeRenderPipelineState(descriptor: pd)

func texture(_ format: MTLPixelFormat, _ w: Int, _ h: Int, _ data: Data, _ bytesPerTexel: Int) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
    let t = device.makeTexture(descriptor: d)!
    data.withUnsafeBytes { t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: w * bytesPerTexel) }
    return t
}
func target() -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: width, height: height, mipmapped: false)
    d.usage = [.renderTarget, .shaderRead]
    d.storageMode = .shared
    return device.makeTexture(descriptor: d)!
}
let outA = target(), outB = target()
var textures: [MTLTexture] = [full ? texture(.rgba32Float, 1, 1, Data(count: 16), 16)
                                   : texture(.rgba32Float, width, height, file("look_" + scene + ".f32"), 16)]
var g = [Int32](repeating: 0, count: 36)                  // the Grids struct of the shader
g[0] = Int32(size); g[1] = Int32(nLevels); g[2] = Int32(restWidth)
for li in 0..<2 {
    let l = layers[min(li, layers.count - 1)]              // with one layer, slots 3 and 4 repeat layer 0 (unused)
    let gs = l["gsize"] as! [Int], go = l["goff"] as! [Int]
    for i in 0..<gs.count { g[4 + 16 * li + i] = Int32(gs[i]); g[12 + 16 * li + i] = Int32(go[i]) }
    let first = file("latents\(min(li, layers.count - 1))_first.r16"), rest = file("latents\(min(li, layers.count - 1))_rest.r32")
    textures.append(texture(.r16Uint, gs[0], gs[0], first, 2))
    textures.append(texture(.r32Uint, restWidth, rest.count / 4 / restWidth, rest, 4))
}
let grids = device.makeBuffer(bytes: g, length: g.count * 4, options: .storageModeShared)!
func buffer(_ name: String) -> MTLBuffer {
    let w = file(name + (real == "half" ? ".f16" : ".f32"))
    return w.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: w.count, options: .storageModeShared)! }
}
let near = buffer("near"), far = buffer("far")

func frame() -> Double {
    let cb = queue.makeCommandBuffer()!
    let rp = MTLRenderPassDescriptor()
    for (i, t) in [outA, outB].enumerated() {
        rp.colorAttachments[i].texture = t
        rp.colorAttachments[i].loadAction = .dontCare
        rp.colorAttachments[i].storeAction = .store
    }
    let enc = cb.makeRenderCommandEncoder(descriptor: rp)!
    enc.setRenderPipelineState(pipeline)
    for (i, t) in textures.enumerated() { enc.setFragmentTexture(t, index: i) }
    enc.setFragmentBuffer(near, offset: 0, index: 0)
    enc.setFragmentBuffer(near, offset: 0, index: 1)
    enc.setFragmentBuffer(grids, offset: 0, index: 2)
    enc.setFragmentBuffer(far, offset: 0, index: 3)
    enc.setFragmentBuffer(far, offset: 0, index: 4)
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
}

for _ in 0..<10 { _ = frame() }
var times = (0..<frames).map { _ in frame() }
times.sort()
print(String(format: "{\"scene\": \"%@\", \"real\": \"%@\", \"frames\": %d, \"pixels\": %d, \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f, \"device\": \"%@\"}",
             scene, real, frames, width * height, times[times.count / 2], times.first!, times.last!, device.name))

var a = [UInt8](repeating: 0, count: width * height * 4), b = a
let region = MTLRegionMake2D(0, 0, width, height)
outA.getBytes(&a, bytesPerRow: width * 4, from: region, mipmapLevel: 0)
outB.getBytes(&b, bytesPerRow: width * 4, from: region, mipmapLevel: 0)
var out = [UInt8](repeating: 0, count: width * height * 8)
for i in 0..<(width * height) { for k in 0..<4 { out[i * 8 + k] = a[i * 4 + k]; out[i * 8 + 4 + k] = b[i * 4 + k] } }
try! Data(out).write(to: URL(fileURLWithPath: folder + "/shader_" + scene + "_" + real + ".u8"))
