// P12.4: codec A's decoder as a Metal fragment shader, to check it against PyTorch and to time it.
//
// Build:  swiftc -O shader/decode_bench.swift -o out/decode_bench
// Run:    out/decode_bench DATA_FOLDER big|small|astc TAPS [FRAMES] [naive|vec|half]   (driven by scripts/shader_bench.py)
//   TAPS 1 = one decode per pixel (point sample). TAPS 4 = four decodes blended (the cost of a bilinear sample).
//   astc   = the baseline: three hardware-decoded ASTC textures sampled with a bilinear sampler.
//   naive  = scalar loops, 32-bit floats: the code closest to ntc/model.py.
//   vec    = the same math in 4-wide vectors (dot products), 32-bit floats.
//   half   = vec with 16-bit floats, the precision the weights are stored in.
// Every frame draws one full-screen triangle into two 8-bit targets of the texture's size (8 channels).
// Time = the GPU's own start and end time of the frame's command buffer, so CPU overhead is not counted.
import Foundation
import Metal

let shaderSource = """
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
static inline float hard_gelu(float x) { return x * clamp(x / 3.0 + 0.5, 0.0, 1.0); }

// The same steps as Codec.features and the MLP in ntc/model.py, for one texel.
#if !VEC
static Out8 decode(int2 texel, texture2d<ushort> lat, const device float* w) {
    float x[IN];
    int gw = lat.get_width(), gh = lat.get_height();
    // Top-left of the 4 latent texels around this texel: floor((texel - 1) / 2), clamped at the edge.
    int x0 = (texel.x - 1) >> 1, y0 = (texel.y - 1) >> 1;
    int xa = clamp(x0, 0, gw - 1), xb = clamp(x0 + 1, 0, gw - 1);
    int ya = clamp(y0, 0, gh - 1), yb = clamp(y0 + 1, 0, gh - 1);
    int2 corner[4] = { int2(xa, ya), int2(xb, ya), int2(xa, yb), int2(xb, yb) };
    for (int i = 0; i < 4; i++) {
        uint code = lat.read(uint2(corner[i])).r;        // 16 bits = 8 latents of 2 bits each
        for (int k = 0; k < CH; k++) x[i * CH + k] = float((code >> (2 * k)) & 3) * (1.0 / 3.0);
    }
    // Positional encoding: triangle waves over 8, 4 and 2 texels, in x and y, two phases each.
    int n = 4 * CH;
    float period = 8.0;
    for (int s = 0; s < 3; s++) {
        float tx = float(texel.x) / period, ty = float(texel.y) / period;
        x[n++] = tri(tx); x[n++] = tri(tx + 0.25); x[n++] = tri(ty); x[n++] = tri(ty + 0.25);
        period *= 0.5;
    }
    float h1[HID], h2[HID];
    const device float* p = w;                           // layer 1: HID x IN weights, then HID biases
    for (int j = 0; j < HID; j++) {
        float s = p[HID * IN + j];
        for (int i = 0; i < IN; i++) s += p[j * IN + i] * x[i];
        h1[j] = hard_gelu(s);
    }
    p += HID * IN + HID;                                 // layer 2: HID x HID weights, then HID biases
    for (int j = 0; j < HID; j++) {
        float s = p[HID * HID + j];
        for (int i = 0; i < HID; i++) s += p[j * HID + i] * h1[i];
        h2[j] = hard_gelu(s);
    }
    p += HID * HID + HID;                                // layer 3: 8 x HID weights, then 8 biases
    Out8 o;
    for (int j = 0; j < 8; j++) {
        float s = p[8 * HID + j];
        for (int i = 0; i < HID; i++) s += p[j * HID + i] * h2[i];
        o.v[j] = s;
    }
    return o;
}
#endif

// The same decoder with 4-wide vectors. REAL is float or half. The weight buffer is bound twice:
// as scalars (for the biases) and as 4-vectors (for the weights), so no pointer casts are needed.
static inline REAL4 hard_gelu4(REAL4 x) { return x * clamp(x / 3.0 + 0.5, 0.0, 1.0); }
static Out8 decode_vec(int2 texel, texture2d<ushort> lat, const device REAL* w, const device REAL4* w4) {
    REAL4 x[IN / 4];
    int gw = lat.get_width(), gh = lat.get_height();
    int x0 = (texel.x - 1) >> 1, y0 = (texel.y - 1) >> 1;
    int xa = clamp(x0, 0, gw - 1), xb = clamp(x0 + 1, 0, gw - 1);
    int ya = clamp(y0, 0, gh - 1), yb = clamp(y0 + 1, 0, gh - 1);
    int2 corner[4] = { int2(xa, ya), int2(xb, ya), int2(xa, yb), int2(xb, yb) };
    for (int i = 0; i < 4; i++) {
        uint code = lat.read(uint2(corner[i])).r;
        x[2 * i] = REAL4((uint4(code) >> uint4(0, 2, 4, 6)) & 3) * (1.0 / 3.0);
        x[2 * i + 1] = REAL4((uint4(code) >> uint4(8, 10, 12, 14)) & 3) * (1.0 / 3.0);
    }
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
#if VEC
        Out8 o = decode_vec(q, lat, w, w4);
#else
        Out8 o = decode(q, lat, w);
#endif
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

let args = CommandLine.arguments
guard args.count >= 4 else {
    print("usage: decode_bench DATA_FOLDER big|small|astc TAPS [FRAMES]")
    exit(1)
}
let folder = args[1], which = args[2], taps = Int(args[3])!
let frames = args.count > 4 ? Int(args[4])! : 50
let variant = args.count > 5 ? args[5] : "naive"
let meta = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: folder + "/meta.json"))) as! [String: Any]
let size = meta["size"] as! Int, grid = meta["grid"] as! Int, channels = meta["channels"] as! Int
let hidden = (meta["hidden"] as! [String: Int])[which] ?? 4   // astc: unused, but the shader source must still compile

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let options = MTLCompileOptions()
let real = variant == "half" ? "half" : "float"
options.preprocessorMacros = ["HID": NSNumber(value: hidden), "TAPS": NSNumber(value: taps),
                              "CH": NSNumber(value: channels), "IN": NSNumber(value: 4 * channels + 12),
                              "VEC": NSNumber(value: variant == "naive" ? 0 : 1),
                              "REAL": real as NSString, "REAL4": (real + "4") as NSString]
let library = try! device.makeLibrary(source: shaderSource, options: options)
let pd = MTLRenderPipelineDescriptor()
pd.vertexFunction = library.makeFunction(name: "vmain")
pd.fragmentFunction = library.makeFunction(name: which == "astc" ? "fastc" : "fmain")
pd.colorAttachments[0].pixelFormat = .rgba8Unorm
pd.colorAttachments[1].pixelFormat = .rgba8Unorm
let pipeline = try! device.makeRenderPipelineState(descriptor: pd)

func target() -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: size, height: size, mipmapped: false)
    d.usage = [.renderTarget, .shaderRead]
    d.storageMode = .shared                              // so the result can be read back directly
    return device.makeTexture(descriptor: d)!
}
let outA = target(), outB = target()

var textures: [MTLTexture] = []
var weights: MTLBuffer? = nil
if which == "astc" {
    // .astc file = 16-byte header, then 16-byte blocks in row order. The block size is in the file name's format list.
    let formats: [String: MTLPixelFormat] = ["4x4": .astc_4x4_ldr, "5x5": .astc_5x5_ldr, "6x6": .astc_6x6_ldr,
                                             "8x8": .astc_8x8_ldr, "10x10": .astc_10x10_ldr, "12x12": .astc_12x12_ldr]
    for entry in meta["astc"] as! [[String: String]] {
        let block = entry["block"]!, n = Int(block.split(separator: "x")[0])!
        let data = try! Data(contentsOf: URL(fileURLWithPath: entry["path"]!)).dropFirst(16)
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: formats[block]!, width: size, height: size, mipmapped: false)
        let t = device.makeTexture(descriptor: d)!
        let blocksWide = (size + n - 1) / n
        data.withUnsafeBytes { raw in
            t.replace(region: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0, slice: 0, withBytes: raw.baseAddress!,
                      bytesPerRow: blocksWide * 16, bytesPerImage: 0)
        }
        textures.append(t)
    }
} else {
    let lat = try! Data(contentsOf: URL(fileURLWithPath: folder + "/latents.r16"))
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Uint, width: grid, height: grid, mipmapped: false)
    let t = device.makeTexture(descriptor: d)!
    lat.withUnsafeBytes { raw in
        t.replace(region: MTLRegionMake2D(0, 0, grid, grid), mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: grid * 2)
    }
    textures.append(t)
    let w = try! Data(contentsOf: URL(fileURLWithPath: folder + "/" + which + (variant == "half" ? ".f16" : ".f32")))
    weights = w.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: w.count, options: .storageModeShared) }
}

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
    if let w = weights {
        enc.setFragmentBuffer(w, offset: 0, index: 0)      // read as scalars
        enc.setFragmentBuffer(w, offset: 0, index: 1)      // the same bytes, read as 4-vectors
    }
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0    // milliseconds on the GPU
}

for _ in 0..<10 { _ = frame() }                          // warm-up: shader compile, caches, clock ramp-up
var times = (0..<frames).map { _ in frame() }
times.sort()
let median = times[times.count / 2]
print(String(format: "{\"which\": \"%@\", \"taps\": %d, \"frames\": %d, \"pixels\": %d, \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f, \"device\": \"%@\", \"variant\": \"%@\"}",
             which, taps, frames, size * size, median, times.first!, times.last!, device.name, variant))

if which != "astc" && taps == 1 {
    // Read the two targets back and store them as (H, W, 8) bytes, the form the Python side compares.
    var a = [UInt8](repeating: 0, count: size * size * 4), b = a
    let region = MTLRegionMake2D(0, 0, size, size)
    outA.getBytes(&a, bytesPerRow: size * 4, from: region, mipmapLevel: 0)
    outB.getBytes(&b, bytesPerRow: size * 4, from: region, mipmapLevel: 0)
    var out = [UInt8](repeating: 0, count: size * size * 8)
    for i in 0..<(size * size) {
        for k in 0..<4 { out[i * 8 + k] = a[i * 4 + k]; out[i * 8 + 4 + k] = b[i * 4 + k] }
    }
    try! Data(out).write(to: URL(fileURLWithPath: folder + "/shader_" + which + "_" + variant + ".u8"))
}
