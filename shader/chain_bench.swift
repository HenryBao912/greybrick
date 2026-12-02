// P13.3: the mip chain codec (ntc/mips.py) as a Metal fragment shader with a trilinear lookup, checked and timed.
//
// Build:  swiftc -O shader/chain_bench.swift -o out/chain_bench
// Run:    out/chain_bench DATA_FOLDER big|small|astc plane|wall [FRAMES] [float|half] [trilinear|stochastic|quad1|quad2|cache]
//         (driven by scripts/chain_shader_bench.py)
// cache (P15.3): no decoder in this pass. The decoded texels sit in an ordinary texture (a cache), found through a page
// table, and the hardware filters them. The cost of filling the cache is the decode time measured by the other modes.
// quad1, quad2 (P15.2): quad-shared filtering, one or two decodes per pixel, nothing random, no frames averaged.
// stochastic (P14.3): ONE decode per pixel. The texel is chosen with the trilinear weights as probabilities, from a
// low-discrepancy sequence over frames; a temporal filter then averages frames. Written also: the mean of 16 frames.
// Per pixel the lookup texture gives (u, v, level, hit): where the pixel lands in level-0 texels and which mip level
// a GPU would pick. The shader then does what a trilinear sampler does, with OUR decoder in place of a texture read:
// 4 texels on each of the two nearest levels, each decoded, rounded to 8 bits, and blended. Up to 8 decodes per pixel.
// astc = the baseline: three ASTC textures with their mip chains, one hardware trilinear sample each.
import Foundation
import Metal

let shaderSource = """
#include <metal_stdlib>
using namespace metal;

struct VOut { float4 pos [[position]]; };
struct FOut { float4 a [[color(0)]]; float4 b [[color(1)]]; };
struct Out8 { float v[8]; };
// Layout of the latent grids: grid j serves mip levels 2j and 2j+1 (ntc/mips.py).
struct Grids { int size0; int n_levels; int rest_width; int pad; int gsize[8]; int goff[8]; };

vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

static inline float tri(float t) { return 2.0 * fabs(2.0 * (t - floor(t)) - 1.0) - 1.0; }
static inline REAL4 hard_gelu4(REAL4 x) { return x * clamp(x / 3.0 + 0.5, 0.0, 1.0); }

// One texel (t) of mip level k. The same steps as MipCodec.features and the MLP.
static Out8 decode(int2 t, int k, texture2d<ushort> lat0, texture2d<uint> rest, constant Grids& g,
                   const device REAL* w, const device REAL4* w4) {
    REAL4 x[IN / 4];
    int j = k >> 1, gw = g.gsize[j];
    bool two = (k & 1) == 0;                             // even level: a grid cell covers 2x2 texels; odd: one texel
    int x0 = two ? ((t.x - 1) >> 1) : t.x, y0 = two ? ((t.y - 1) >> 1) : t.y;
    int xa = max(x0, 0), xb = min(x0 + 1, gw - 1), ya = max(y0, 0), yb = min(y0 + 1, gw - 1);
    int2 corner[4] = { int2(xa, ya), int2(xb, ya), int2(xa, yb), int2(xb, yb) };
    for (int i = 0; i < 4; i++) {
        if (j == 0) {                                    // first grid: 8 latents of 2 bits in one 16-bit texel
            uint code = lat0.read(uint2(corner[i])).r;
            x[2 * i] = REAL4((uint4(code) >> uint4(0, 2, 4, 6)) & 3) * (1.0 / 3.0);
            x[2 * i + 1] = REAL4((uint4(code) >> uint4(8, 10, 12, 14)) & 3) * (1.0 / 3.0);
        } else {                                         // smaller grids: 8 latents of 4 bits in one 32-bit texel
            int idx = g.goff[j] + corner[i].y * gw + corner[i].x;
            uint code = rest.read(uint2(idx % g.rest_width, idx / g.rest_width)).r;
            x[2 * i] = REAL4((uint4(code) >> uint4(0, 4, 8, 12)) & 15) * (1.0 / 15.0);
            x[2 * i + 1] = REAL4((uint4(code) >> uint4(16, 20, 24, 28)) & 15) * (1.0 / 15.0);
        }
    }
    float period = 8.0;
    for (int s = 0; s < 3; s++) {                        // positional encoding inside the level
        float tx = float(t.x) / period, ty = float(t.y) / period;
        x[8 + s] = REAL4(float4(tri(tx), tri(tx + 0.25), tri(ty), tri(ty + 0.25)));
        period *= 0.5;
    }
    x[11] = REAL4(0); x[12] = REAL4(0); x[13] = REAL4(0);
    x[11 + (k >> 2)][k & 3] = 1.0;                       // one-hot level input: it only selects a bias per neuron
    const int in4 = IN / 4, hid4 = HID / 4;
    REAL4 h1[HID / 4], h2[HID / 4];
    int base = 0;                                        // offset of the current layer, in scalars
    for (int j4 = 0; j4 < hid4; j4++) {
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
    for (int n = 0; n < 8; n++) {
        REAL d = w[base + 8 * HID + n];
        for (int i = 0; i < hid4; i++) d += dot(w4[base / 4 + n * hid4 + i], h2[i]);
        o.v[n] = floor(saturate(float(d)) * 255.0 + 0.5) / 255.0;   // a decoded texel is an 8-bit value
    }
    return o;
}

// A hash of the pixel index to a number in [0, 1): the fixed random offset of this pixel.
static inline float hash01(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return float(x >> 8) * (1.0 / 16777216.0);
}

fragment FOut fmain(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], texture2d<ushort> lat0 [[texture(1)]],
                    texture2d<uint> rest [[texture(2)]], const device REAL* w [[buffer(0)]],
                    const device REAL4* w4 [[buffer(1)]], constant Grids& g [[buffer(2)]]) {
    float4 q = look.read(uint2(in.pos.xy));              // u, v (level-0 texels), mip level, hit
    FOut r;
    r.a = float4(0); r.b = float4(0);
    if (q.w < 0.5) return r;                             // this pixel does not show the material
    float lod = clamp(q.z, 0.0, float(g.n_levels - 1));
    int lo = int(floor(lod));
    float frac = lod - float(lo);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#if STOCH
    // Three numbers in [0, 1) per pixel and frame: offset of the pixel + frame x the R3 constants (g.pad = frame index).
    uint px = uint(in.pos.x) + uint(in.pos.y) * 8192u;
    float3 rnd = fract(float3(hash01(px), hash01(px + 0x9E3779B9u), hash01(px + 0x7F4A7C15u))
                       + float(g.pad) * float3(0.8191725, 0.6710436, 0.5497005));
    int k1 = min(lo + (rnd.x < frac ? 1 : 0), g.n_levels - 1), size1 = g.size0 >> k1;    // the upper level with probability frac
    float gx = q.x / float(1 << k1) - 0.5, gy = q.y / float(1 << k1) - 0.5;
    float bx = floor(gx), by = floor(gy);
    int sx = ((int(bx) + (rnd.y < gx - bx ? 1 : 0)) % size1 + size1) % size1;            // the right texel with probability = its weight
    int sy = ((int(by) + (rnd.z < gy - by ? 1 : 0)) % size1 + size1) % size1;
    Out8 one = decode(int2(sx, sy), k1, lat0, rest, g, w, w4);
    for (int n = 0; n < 8; n++) acc[n] = one.v[n];
#else
    for (int s = 0; s < 2; s++) {                        // the two nearest mip levels
        float wl = s == 0 ? 1.0 - frac : frac;
        if (wl == 0.0) continue;
        int k = min(lo + s, g.n_levels - 1), size = g.size0 >> k;
        float fx = q.x / float(1 << k) - 0.5, fy = q.y / float(1 << k) - 0.5;   // texel centres sit at integer + 0.5
        float x0 = floor(fx), y0 = floor(fy), ax = fx - x0, ay = fy - y0;
        for (int c = 0; c < 4; c++) {                    // bilinear: 4 texels, each one a decode; the texture repeats
            int tx = ((int(x0) + (c & 1)) % size + size) % size, ty = ((int(y0) + (c >> 1)) % size + size) % size;
            float wt = wl * ((c & 1) ? ax : 1.0 - ax) * ((c >> 1) ? ay : 1.0 - ay);
            Out8 o = decode(int2(tx, ty), k, lat0, rest, g, w, w4);
            for (int n = 0; n < 8; n++) acc[n] += wt * o.v[n];
        }
    }
#endif
    r.a = float4(acc[0], acc[1], acc[2], acc[3]);
    r.b = float4(acc[4], acc[5], acc[6], acc[7]);
    return r;
}

#if QUAD
// P15.2: quad-shared filtering. A GPU shades pixels in 2x2 quads. The four pixels of a quad decode the four texels of
// ONE 2x2 block (the block around the quad centre), one texel each, and read the other three from their neighbours
// through dfdx / dfdy. Each pixel then does a bilinear blend of the block with its own position (clamped when it lies
// outside the block). QUAD = 1: one block on the nearest level. QUAD = 2: a block on each of the two nearest levels
// (two decodes per pixel), blended by the pixel's own level fraction. The same steps as scripts/render_plane_quad.py.
fragment FOut fquad(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], texture2d<ushort> lat0 [[texture(1)]],
                    texture2d<uint> rest [[texture(2)]], const device REAL* w [[buffer(0)]],
                    const device REAL4* w4 [[buffer(1)]], constant Grids& g [[buffer(2)]]) {
    uint2 p = uint2(in.pos.xy), first = p & ~uint2(1);   // first = the top-left pixel of this quad
    int2 d = int2(p & uint2(1));                          // this pixel's place in the quad: it decodes that corner of the block
    float top = float(g.n_levels - 1);
    float2 centre = float2(0);
    float lod_quad = 0, any_hit = 0;
    for (int i = 0; i < 4; i++) {                         // the same four reads in all four pixels: one centre, one level
        float4 qi = look.read(first + uint2(i & 1, i >> 1));
        centre += 0.25 * qi.xy;
        lod_quad += 0.25 * clamp(qi.z, 0.0, top);
        any_hit = max(any_hit, qi.w);
    }
    FOut r;
    r.a = float4(0); r.b = float4(0);
    if (any_hit < 0.5) return r;                          // the whole quad misses the material (the same answer in all four pixels)
    float4 q = look.read(p);
#if QUAD == 1
    int k0 = int(floor(lod_quad + 0.5));                  // the nearest level
    float share[1] = { 1.0 };
#else
    int k0 = int(floor(lod_quad));                        // the two nearest levels
    float f = clamp(clamp(q.z, 0.0, top) - float(k0), 0.0, 1.0);
    float share[2] = { 1.0 - f, f };
#endif
    float sx = d.x == 0 ? 1.0 : -1.0, sy = d.y == 0 ? 1.0 : -1.0;   // towards the neighbour inside the quad
    float4 out_a = float4(0), out_b = float4(0);
    for (int s = 0; s < QUAD; s++) {
        int k = min(k0 + s, g.n_levels - 1), size = g.size0 >> k;
        float scale = 1.0 / float(1 << k);
        float x0 = floor(centre.x * scale - 0.5), y0 = floor(centre.y * scale - 0.5);   // the block: texels x0, x0+1 and y0, y0+1
        int tx = ((int(x0) + d.x) % size + size) % size, ty = ((int(y0) + d.y) % size + size) % size;
        Out8 o = decode(int2(tx, ty), k, lat0, rest, g, w, w4);
        float4 own_a = float4(o.v[0], o.v[1], o.v[2], o.v[3]), own_b = float4(o.v[4], o.v[5], o.v[6], o.v[7]);
        // dfdx(v) = v(right pixel) - v(left pixel) inside the quad, so v + sx * dfdx(v) is the horizontal neighbour's value.
        float4 hor_a = own_a + sx * dfdx(own_a), hor_b = own_b + sx * dfdx(own_b);
        float4 ver_a = own_a + sy * dfdy(own_a), ver_b = own_b + sy * dfdy(own_b);
        float4 dia_a = hor_a + sy * dfdy(hor_a), dia_b = hor_b + sy * dfdy(hor_b);
        float ax = clamp(q.x * scale - 0.5 - x0, 0.0, 1.0), ay = clamp(q.y * scale - 0.5 - y0, 0.0, 1.0);
        float wx = d.x == 0 ? 1.0 - ax : ax, wy = d.y == 0 ? 1.0 - ay : ay;             // weight of this pixel's own column and row
        out_a += share[s] * (own_a * wx * wy + hor_a * (1.0 - wx) * wy + ver_a * wx * (1.0 - wy) + dia_a * (1.0 - wx) * (1.0 - wy));
        out_b += share[s] * (own_b * wx * wy + hor_b * (1.0 - wx) * wy + ver_b * wx * (1.0 - wy) + dia_b * (1.0 - wx) * (1.0 - wy));
    }
    if (q.w < 0.5) return r;                              // decoded for the neighbours' sake, but this pixel shows nothing
    r.a = out_a; r.b = out_b;
    return r;
}
#endif

// P15.3: sampling a texel cache. The decoded chain is stored as tiles in two RGBA8 textures (8 channels). Per level:
// one read of the page table (where is this tile in the cache?), then one hardware bilinear sample of each texture.
// Two levels blended by the level fraction give the trilinear result: 2 page reads and 4 bilinear samples per pixel.
struct Cache { int size0; int n_levels; int tile; int page_width; int page_row[12]; };
fragment FOut fcache(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], texture2d<ushort> page [[texture(1)]],
                     texture2d<float> cache_a [[texture(2)]], texture2d<float> cache_b [[texture(3)]], constant Cache& c [[buffer(2)]]) {
    constexpr sampler smp(filter::linear, mip_filter::none, address::clamp_to_edge);
    float4 q = look.read(uint2(in.pos.xy));
    FOut r;
    r.a = float4(0); r.b = float4(0);
    if (q.w < 0.5) return r;
    float lod = clamp(q.z, 0.0, float(c.n_levels - 1));
    int lo = int(floor(lod));
    float frac = lod - float(lo);
    float2 inv = 1.0 / float2(cache_a.get_width(), cache_a.get_height());
    for (int s = 0; s < 2; s++) {
        float wl = s == 0 ? 1.0 - frac : frac;
        if (wl == 0.0) continue;
        int k = min(lo + s, c.n_levels - 1), size = c.size0 >> k, tile = min(c.tile, size);
        float2 t = q.xy / float(1 << k);                  // position in level-k texels; the texture repeats
        t -= floor(t / float(size)) * float(size);
        int2 id = min(int2(t) / tile, int2(size / tile - 1));
        uint2 origin = uint2(page.read(uint2(id.x, c.page_row[k] + id.y)).rg);   // where the tile sits in the cache
        float2 uv = (float2(origin) + t - float2(id * tile)) * inv;
        r.a += wl * cache_a.sample(smp, uv);
        r.b += wl * cache_b.sample(smp, uv);
    }
    return r;
}

// Baseline: three ASTC textures with mip chains, each sampled once with hardware trilinear filtering at the same level.
fragment FOut fastc(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], texture2d<float> color [[texture(1)]],
                    texture2d<float> normal [[texture(2)]], texture2d<float> packed [[texture(3)]]) {
    constexpr sampler smp(filter::linear, mip_filter::linear, address::repeat);
    float4 q = look.read(uint2(in.pos.xy));
    FOut r;
    r.a = float4(0); r.b = float4(0);
    if (q.w < 0.5) return r;
    float2 uv = q.xy / float(color.get_width());
    float4 c = color.sample(smp, uv, level(q.z)), nrm = normal.sample(smp, uv, level(q.z)), pk = packed.sample(smp, uv, level(q.z));
    r.a = float4(c.rgb, nrm.r);
    r.b = float4(nrm.g, nrm.b, pk.g, pk.r);
    return r;
}
"""

let args = CommandLine.arguments
guard args.count >= 4 else {
    print("usage: chain_bench DATA_FOLDER big|small|astc plane|wall [FRAMES] [float|half] [trilinear|stochastic|quad1|quad2]")
    exit(1)
}
let folder = args[1], which = args[2], scene = args[3]
let frames = args.count > 4 ? Int(args[4])! : 50
let real = args.count > 5 ? args[5] : "half"
let mode = args.count > 6 ? args[6] : "trilinear"
let stochastic = mode == "stochastic"
let quad = mode == "quad1" ? 1 : mode == "quad2" ? 2 : 0
let cached = mode == "cache"
func file(_ name: String) -> Data { return try! Data(contentsOf: URL(fileURLWithPath: folder + "/" + name)) }
let meta = try! JSONSerialization.jsonObject(with: file("meta.json")) as! [String: Any]
let size = meta["size"] as! Int, width = meta["width"] as! Int, height = meta["height"] as! Int
let hidden = (meta["hidden"] as! [String: Int])[which] ?? 4   // astc: unused, but the shader source must still compile
let gsize = meta["gsize"] as! [Int], goff = meta["goff"] as! [Int], restWidth = meta["rest_width"] as! Int

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let options = MTLCompileOptions()
options.preprocessorMacros = ["HID": NSNumber(value: hidden), "IN": NSNumber(value: meta["in_dim"] as! Int),
                              "REAL": real as NSString, "REAL4": (real + "4") as NSString,
                              "STOCH": NSNumber(value: stochastic ? 1 : 0), "QUAD": NSNumber(value: quad)]
let library = try! device.makeLibrary(source: shaderSource, options: options)
let pd = MTLRenderPipelineDescriptor()
pd.vertexFunction = library.makeFunction(name: "vmain")
pd.fragmentFunction = library.makeFunction(name: which == "astc" ? "fastc" : cached ? "fcache" : quad > 0 ? "fquad" : "fmain")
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
var textures = [texture(.rgba32Float, width, height, file("look_" + scene + ".f32"), 16)]
var weights: MTLBuffer? = nil, grids: MTLBuffer? = nil
if which == "astc" {
    let formats: [String: MTLPixelFormat] = ["4x4": .astc_4x4_ldr, "5x5": .astc_5x5_ldr, "6x6": .astc_6x6_ldr,
                                             "8x8": .astc_8x8_ldr, "10x10": .astc_10x10_ldr, "12x12": .astc_12x12_ldr]
    for entry in meta["astc"] as! [[String: Any]] {
        let block = entry["block"] as! String, n = Int(block.split(separator: "x")[0])!
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: formats[block]!, width: size, height: size, mipmapped: true)
        let t = device.makeTexture(descriptor: d)!
        for (level, path) in (entry["levels"] as! [String]).enumerated() {
            let s = max(1, size >> level)
            let data = try! Data(contentsOf: URL(fileURLWithPath: path)).dropFirst(16)   // skip the .astc file header
            data.withUnsafeBytes { raw in
                t.replace(region: MTLRegionMake2D(0, 0, s, s), mipmapLevel: level, slice: 0, withBytes: raw.baseAddress!,
                          bytesPerRow: ((s + n - 1) / n) * 16, bytesPerImage: 0)
            }
        }
        textures.append(t)
    }
} else if cached {
    let cm = meta["cache"] as! [String: Any]
    let cw = cm["width"] as! Int, ch = cm["height"] as! Int, pw = cm["page_width"] as! Int, rows = cm["page_row"] as! [Int]
    let page = file("cache_page.rg16")
    textures.append(texture(.rg16Uint, pw, page.count / 4 / pw, page, 4))
    textures.append(texture(.rgba8Unorm, cw, ch, file("cache_" + which + "_a.rgba8"), 4))
    textures.append(texture(.rgba8Unorm, cw, ch, file("cache_" + which + "_b.rgba8"), 4))
    var g = [Int32](repeating: 0, count: 16)            // the Cache struct of the shader
    g[0] = Int32(size); g[1] = Int32(meta["n_levels"] as! Int); g[2] = Int32(cm["tile"] as! Int); g[3] = Int32(pw)
    for i in 0..<rows.count { g[4 + i] = Int32(rows[i]) }
    grids = device.makeBuffer(bytes: g, length: 64, options: .storageModeShared)
} else {
    textures.append(texture(.r16Uint, gsize[0], gsize[0], file("latents0.r16"), 2))
    let rest = file("latents_rest.r32")
    textures.append(texture(.r32Uint, restWidth, rest.count / 4 / restWidth, rest, 4))
    let w = file(which + (real == "half" ? ".f16" : ".f32"))
    weights = w.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: w.count, options: .storageModeShared) }
    var g = [Int32](repeating: 0, count: 20)            // the Grids struct of the shader
    g[0] = Int32(size); g[1] = Int32(meta["n_levels"] as! Int); g[2] = Int32(restWidth)
    for i in 0..<gsize.count { g[4 + i] = Int32(gsize[i]); g[12 + i] = Int32(goff[i]) }
    grids = device.makeBuffer(bytes: g, length: 80, options: .storageModeShared)
}

func frame(_ index: Int = 0) -> Double {
    if !cached { grids?.contents().storeBytes(of: Int32(index), toByteOffset: 12, as: Int32.self) }   // Grids.pad = the frame index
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
        enc.setFragmentBuffer(w, offset: 0, index: 0)      // the weights read as scalars
        enc.setFragmentBuffer(w, offset: 0, index: 1)      // the same bytes read as 4-vectors
    }
    if let g = grids { enc.setFragmentBuffer(g, offset: 0, index: 2) }
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
}

for i in 0..<10 { _ = frame(i) }
var times = (0..<frames).map { frame($0) }
times.sort()
print(String(format: "{\"which\": \"%@\", \"scene\": \"%@\", \"real\": \"%@\", \"frames\": %d, \"pixels\": %d, \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f, \"device\": \"%@\", \"mode\": \"%@\"}",
             which, scene, real, frames, width * height, times[times.count / 2], times.first!, times.last!, device.name,
             mode))

if which != "astc" {
    // Read the two targets back as (H, W, 8). Trilinear: one frame as bytes. Stochastic: the mean of frames 1 to 16 as
    // floats, which is what an ideal temporal filter would show after 16 frames.
    var a = [UInt8](repeating: 0, count: width * height * 4), b = a
    let region = MTLRegionMake2D(0, 0, width, height)
    var sum = [Float](repeating: 0, count: width * height * 8)
    let count = stochastic ? 16 : 1
    for f in 1...count {
        if stochastic { _ = frame(f) }
        outA.getBytes(&a, bytesPerRow: width * 4, from: region, mipmapLevel: 0)
        outB.getBytes(&b, bytesPerRow: width * 4, from: region, mipmapLevel: 0)
        for i in 0..<(width * height) {
            for k in 0..<4 { sum[i * 8 + k] += Float(a[i * 4 + k]); sum[i * 8 + 4 + k] += Float(b[i * 4 + k]) }
        }
    }
    let base = folder + "/shader_" + which + "_" + scene + "_" + real + (quad > 0 || cached ? "_" + mode : "")
    if stochastic {
        let meanFrames = sum.map { $0 / Float(count) }
        try! meanFrames.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: base + "_stoch16.f32"))
    } else {
        try! Data(sum.map { UInt8($0) }).write(to: URL(fileURLWithPath: base + ".u8"))
    }
}
