// P15.3b: the texel cache as a working prototype, end to end, on a moving camera.
//
// Build:  swiftc -O shader/cache_demo.swift -o out/cache_demo_bin
// Run:    out/cache_demo_bin DATA_FOLDER MOVE_FOLDER big|small [REPEATS]      (driven by scripts/cache_demo.py)
//         out/cache_demo_bin DATA_FOLDER MOVE_FOLDER big|small REPEATS loop BUDGET CAPACITY [FRAMES_TO_SAVE]     (P15.4, see the end of the file)
// Every frame does two GPU passes:
//   1. fill    for each tile that came into view this frame: decode its 64x64 texels (plus a 1-texel border, so the
//              hardware can filter across the tile edge) with OUR decoder into a small staging texture, then copy
//              each tile to a free slot of the cache texture. (Drawing straight into the large cache texture made the
//              pass cost grow with the size of the cache, not with the number of new tiles.)
//   2. sample  every pixel: look up its tile in the page table, then one hardware bilinear sample of the cache per
//              level; two levels blended = trilinear. No decoder runs here.
// Which tiles a frame needs is worked out on the CPU from the camera (scripts/cache_demo.py). A real engine gets it
// from a small feedback pass; that part is not built. Nothing is evicted: the path is one second long.
// decode() below is a copy of the function in shader/chain_bench.swift.
import Foundation
import Metal

let shaderSource = """
#include <metal_stdlib>
using namespace metal;

struct VOut { float4 pos [[position]]; };
struct FOut { float4 a [[color(0)]]; float4 b [[color(1)]]; };
struct Out8 { float v[8]; };
struct Grids { int size0; int n_levels; int rest_width; int pad; int gsize[8]; int goff[8]; };
struct Cache { int size0; int n_levels; int tile; int page_width; int page_row[12]; int atlas; int slots; int stage_height; int jitter;
               int materials; int page_rows; int p0; int p1; };
struct Tile { int level; int tx; int ty; int slot_x; int slot_y; int p0; int p1; int p2; };   // one tile to decode into one slot
struct TOut { float4 pos [[position]]; int level [[flat]]; int2 first [[flat]]; float2 slot [[flat]]; };

static inline float tri(float t) { return 2.0 * fabs(2.0 * (t - floor(t)) - 1.0) - 1.0; }
static inline REAL4 hard_gelu4(REAL4 x) { return x * clamp(x / 3.0 + 0.5, 0.0, 1.0); }

// One texel (t) of mip level k. The same steps as MipCodec.features and the MLP (copied from chain_bench.swift).
static Out8 decode(int2 t, int k, texture2d<ushort> lat0, texture2d<uint> rest, constant Grids& g,
                   const device REAL* w, const device REAL4* w4) {
    REAL4 x[IN / 4];
    int j = k >> 1, gw = g.gsize[j];
    bool two = (k & 1) == 0;
    int x0 = two ? ((t.x - 1) >> 1) : t.x, y0 = two ? ((t.y - 1) >> 1) : t.y;
    int xa = max(x0, 0), xb = min(x0 + 1, gw - 1), ya = max(y0, 0), yb = min(y0 + 1, gw - 1);
    int2 corner[4] = { int2(xa, ya), int2(xb, ya), int2(xa, yb), int2(xb, yb) };
    for (int i = 0; i < 4; i++) {
        if (j == 0) {
            uint code = lat0.read(uint2(corner[i])).r;
            x[2 * i] = REAL4((uint4(code) >> uint4(0, 2, 4, 6)) & 3) * (1.0 / 3.0);
            x[2 * i + 1] = REAL4((uint4(code) >> uint4(8, 10, 12, 14)) & 3) * (1.0 / 3.0);
        } else {
            int idx = g.goff[j] + corner[i].y * gw + corner[i].x;
            uint code = rest.read(uint2(idx % g.rest_width, idx / g.rest_width)).r;
            x[2 * i] = REAL4((uint4(code) >> uint4(0, 4, 8, 12)) & 15) * (1.0 / 15.0);
            x[2 * i + 1] = REAL4((uint4(code) >> uint4(16, 20, 24, 28)) & 15) * (1.0 / 15.0);
        }
    }
    float period = 8.0;
    for (int s = 0; s < 3; s++) {
        float tx = float(t.x) / period, ty = float(t.y) / period;
        x[8 + s] = REAL4(float4(tri(tx), tri(tx + 0.25), tri(ty), tri(ty + 0.25)));
        period *= 0.5;
    }
    x[11] = REAL4(0); x[12] = REAL4(0); x[13] = REAL4(0);
    x[11 + (k >> 2)][k & 3] = 1.0;
    const int in4 = IN / 4, hid4 = HID / 4;
    REAL4 h1[HID / 4], h2[HID / 4];
    int base = 0;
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
        o.v[n] = floor(saturate(float(d)) * 255.0 + 0.5) / 255.0;
    }
    return o;
}

// Pass 1, fill. One instance per new tile: a square of (tile + 2)^2 pixels in the staging texture, tiles side by side.
vertex TOut vtile(uint vid [[vertex_id]], uint iid [[instance_id]], const device Tile* tiles [[buffer(0)]], constant Cache& c [[buffer(1)]]) {
    Tile t = tiles[iid];
    int size = c.size0 >> t.level, tile = min(c.tile, size);
    uint i = iid + uint(t.p0);                            // the i-th new tile of this frame (p0: tiles drawn before this draw call)
    float2 place = float2(i % uint(c.slots), i / uint(c.slots)) * float(c.tile + 2);
    float2 px = place + float2(vid & 1, vid >> 1) * float(tile + 2);
    TOut o;
    o.pos = float4(px.x / float(c.atlas) * 2.0 - 1.0, 1.0 - px.y / float(c.stage_height) * 2.0, 0.0, 1.0);
    o.level = t.level;
    o.first = int2(t.tx, t.ty) * tile - 1;                // the texel of the slot's top-left pixel: one before the tile (the border)
    o.slot = place;
    return o;
}
fragment FOut ftile(TOut in [[stage_in]], texture2d<ushort> lat0 [[texture(1)]], texture2d<uint> rest [[texture(2)]],
                    const device REAL* w [[buffer(0)]], const device REAL4* w4 [[buffer(1)]], constant Grids& g [[buffer(2)]]) {
    int size = g.size0 >> in.level;
    int2 t = ((in.first + int2(in.pos.xy - in.slot)) % size + size) % size;    // the texture repeats, so the border wraps
    Out8 o = decode(t, in.level, lat0, rest, g, w, w4);
    FOut r;
    r.a = float4(o.v[0], o.v[1], o.v[2], o.v[3]);
    r.b = float4(o.v[4], o.v[5], o.v[6], o.v[7]);
    return r;
}

// Pass 2, sample. The same as fcache in chain_bench.swift, with tiles anywhere in the cache.
vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}
fragment FOut fsample(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], texture2d<ushort> page [[texture(1)]],
                      texture2d<float> cache_a [[texture(2)]], texture2d<float> cache_b [[texture(3)]], constant Cache& c [[buffer(2)]]) {
    constexpr sampler smp(filter::linear, mip_filter::none, address::clamp_to_edge);
    float4 q = look.read(uint2(in.pos.xy));               // u, v (level-0 texels), mip level, hit
    FOut r;
    r.a = float4(0); r.b = float4(0);
    if (q.w < 0.5) return r;
    float lod = clamp(q.z, 0.0, float(c.n_levels - 1));
    int lo = int(floor(lod));
    float frac = lod - float(lo);
    for (int s = 0; s < 2; s++) {
        float wl = s == 0 ? 1.0 - frac : frac;
        if (wl == 0.0) continue;
        int k = min(lo + s, c.n_levels - 1), size = c.size0 >> k, tile = min(c.tile, size);
        float2 t = q.xy / float(1 << k);                  // position in level-k texels; the texture repeats
        t -= floor(t / float(size)) * float(size);
        int2 id = min(int2(t) / tile, int2(size / tile - 1));
        uint2 origin = uint2(page.read(uint2(id.x, c.page_row[k] + id.y)).rg);   // where the tile's first texel sits in the cache
        float2 uv = (float2(origin) + t - float2(id * tile)) / float(c.atlas);
        r.a += wl * cache_a.sample(smp, uv);
        r.b += wl * cache_b.sample(smp, uv);
    }
    return r;
}

// P15.5: with eight materials in view, each 2048x2048 repeat of the plane shows one of them. One material: always 0.
static inline int material_of(float2 uv, constant Cache& c) {
    return (int(floor(uv.x / float(c.size0))) + 3 * int(floor(uv.y / float(c.size0)))) & (c.materials - 1);
}

// P15.4, sampling with a fallback. If a tile is not in the cache (page table entry 0), use the next coarser level
// that is. Levels 5 and up are always in the cache, so the search always ends. Every material has its own block of
// rows in the page table; the cache itself is shared.
fragment FOut fsample_fallback(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], texture2d<ushort> page [[texture(1)]],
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
    int rows = material_of(q.xy, c) * c.page_rows;        // where this material's page table starts
    for (int s = 0; s < 2; s++) {
        float wl = s == 0 ? 1.0 - frac : frac;
        if (wl == 0.0) continue;
        for (int k = min(lo + s, c.n_levels - 1); k < c.n_levels; k++) {
            int size = c.size0 >> k, tile = min(c.tile, size);
            float2 t = q.xy / float(1 << k);
            t -= floor(t / float(size)) * float(size);
            int2 id = min(int2(t) / tile, int2(size / tile - 1));
            uint2 origin = uint2(page.read(uint2(id.x, rows + c.page_row[k] + id.y)).rg);
            if (origin.x == 0u) continue;                 // not in the cache: try the next coarser level
            float2 uv = (float2(origin) + t - float2(id * tile)) * inv;
            r.a += wl * cache_a.sample(smp, uv, level(0.0));
            r.b += wl * cache_b.sample(smp, uv, level(0.0));
            break;
        }
    }
    return r;
}

// P15.4, the feedback pass, drawn at 1/8 resolution. Each pixel reports which tile the screen pixel at
// (8 x + jitter) wants on the two levels of its trilinear lookup, packed as
// material << 13 | level << 10 | tile y << 5 | tile x. 0xFFFF = nothing wanted (levels 5 and up are always present
// and never asked for). The jitter changes every frame, so over 64 frames every screen pixel is asked once.
struct Feed { uint4 v [[color(0)]]; };
fragment Feed ffeedback(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], constant Cache& c [[buffer(2)]]) {
    float4 q = look.read(uint2(in.pos.xy) * 8u + uint2(c.jitter & 7, c.jitter >> 3));
    Feed r;
    r.v = uint4(0xFFFFu, 0xFFFFu, 0u, 0u);
    if (q.w < 0.5) return r;
    float lod = clamp(q.z, 0.0, float(c.n_levels - 1));
    int lo = int(floor(lod));
    for (int s = 0; s < 2; s++) {
        if (s == 1 && lod == float(lo)) continue;         // the upper level has no weight
        int k = min(lo + s, c.n_levels - 1), size = c.size0 >> k, tile = min(c.tile, size);
        if (k >= 5) continue;
        float2 t = q.xy / float(1 << k);
        t -= floor(t / float(size)) * float(size);
        int2 id = min(int2(t) / tile, int2(size / tile - 1));
        r.v[s] = uint(material_of(q.xy, c) << 13 | k << 10 | id.y << 5 | id.x);
    }
    return r;
}
"""

let args = CommandLine.arguments
guard args.count >= 4 else { print("usage: cache_demo_bin DATA_FOLDER MOVE_FOLDER big|small [REPEATS [loop BUDGET CAPACITY]]"); exit(1) }
let folder = args[1], moveFolder = args[2], which = args[3]       // folder: one data folder, or eight separated by commas (loop mode)
let firstFolder = String(folder.split(separator: ",")[0])
let repeats = args.count > 4 ? Int(args[4])! : 5
func file(_ path: String) -> Data { return try! Data(contentsOf: URL(fileURLWithPath: path)) }
let meta = try! JSONSerialization.jsonObject(with: file(firstFolder + "/meta.json")) as! [String: Any]
let demo = try! JSONSerialization.jsonObject(with: file(moveFolder + "/demo.json")) as! [String: Any]
let size = meta["size"] as! Int, width = meta["width"] as! Int, height = meta["height"] as! Int
let hidden = (meta["hidden"] as! [String: Int])[which]!
let gsize = meta["gsize"] as! [Int], goff = meta["goff"] as! [Int], restWidth = meta["rest_width"] as! Int
let counts = demo["new_tiles"] as! [Int], atlas = demo["atlas"] as! Int, pageWidth = demo["page_width"] as! Int
let pageRow = demo["page_row"] as! [Int], pageRows = demo["page_rows"] as! Int, tile = demo["tile"] as! Int
let frames = counts.count
var starts = [0]
for c in counts { starts.append(starts.last! + c) }

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let options = MTLCompileOptions()
options.preprocessorMacros = ["HID": NSNumber(value: hidden), "IN": NSNumber(value: meta["in_dim"] as! Int),
                              "REAL": "half" as NSString, "REAL4": "half4" as NSString]
let library = try! device.makeLibrary(source: shaderSource, options: options)
func pipeline(_ vertex: String, _ fragment: String, feedback: Bool = false) -> MTLRenderPipelineState {
    let pd = MTLRenderPipelineDescriptor()
    pd.vertexFunction = library.makeFunction(name: vertex)
    pd.fragmentFunction = library.makeFunction(name: fragment)
    pd.colorAttachments[0].pixelFormat = feedback ? .rg16Uint : .rgba8Unorm
    if !feedback { pd.colorAttachments[1].pixelFormat = .rgba8Unorm }
    return try! device.makeRenderPipelineState(descriptor: pd)
}
let fillPipeline = pipeline("vtile", "ftile"), samplePipeline = pipeline("vmain", "fsample")

func texture(_ format: MTLPixelFormat, _ w: Int, _ h: Int, _ data: Data?, _ bytesPerTexel: Int, target: Bool = false) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
    if target { d.usage = [.renderTarget, .shaderRead] }
    d.storageMode = .shared
    let t = device.makeTexture(descriptor: d)!
    if let data = data {
        data.withUnsafeBytes { t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: w * bytesPerTexel) }
    }
    return t
}
// The camera of every frame, loaded before anything is timed. If the program read a file between frames the GPU
// would sit idle most of the time and drop to a low clock, and the same work then measures several times slower.
let looks = (0..<frames).map { texture(.rgba32Float, width, height, file(moveFolder + String(format: "/look_%03d.f32", $0)), 16) }
let lat0 = texture(.r16Uint, gsize[0], gsize[0], file(firstFolder + "/latents0.r16"), 2)
let restData = file(firstFolder + "/latents_rest.r32")
let rest = texture(.r32Uint, restWidth, restData.count / 4 / restWidth, restData, 4)
let page = texture(.rg16Uint, pageWidth, pageRows, nil, 4)
let cacheA = texture(.rgba8Unorm, atlas, atlas, nil, 4, target: true), cacheB = texture(.rgba8Unorm, atlas, atlas, nil, 4, target: true)
let slots = atlas / (tile + 2)                           // slots per row, in the cache and in the staging texture
// Two staging textures: one row of slots for an ordinary frame, and a tall one for the first frame. A render pass
// writes out its whole target, so a small target keeps the fixed cost of the fill pass small.
let stageHeights = [tile + 2, ((counts.max()! + slots - 1) / slots) * (tile + 2)]
let stages = stageHeights.map { (texture(.rgba8Unorm, atlas, $0, nil, 4, target: true), texture(.rgba8Unorm, atlas, $0, nil, 4, target: true)) }
let outA = texture(.rgba8Unorm, width, height, nil, 4, target: true), outB = texture(.rgba8Unorm, width, height, nil, 4, target: true)
let w = file(firstFolder + "/" + which + ".f16")
let weights = w.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: w.count, options: .storageModeShared)! }
var g = [Int32](repeating: 0, count: 20)                 // the Grids struct
g[0] = Int32(size); g[1] = Int32(meta["n_levels"] as! Int); g[2] = Int32(restWidth)
for i in 0..<gsize.count { g[4 + i] = Int32(gsize[i]); g[12 + i] = Int32(goff[i]) }
let grids = device.makeBuffer(bytes: g, length: 80, options: .storageModeShared)!
var c = [Int32](repeating: 0, count: 24)                 // the Cache struct
c[0] = Int32(size); c[1] = Int32(meta["n_levels"] as! Int); c[2] = Int32(tile); c[3] = Int32(pageWidth); c[16] = Int32(atlas)
c[17] = Int32(slots); c[20] = 1; c[21] = Int32(pageRows)   // one material unless the loop below says otherwise
for i in 0..<pageRow.count { c[4 + i] = Int32(pageRow[i]) }
let caches: [MTLBuffer] = stageHeights.map { h in            // the same constants with the height of each staging texture
    c[18] = Int32(h)
    return device.makeBuffer(bytes: c, length: 96, options: .storageModeShared)!
}
let cache = caches[0]
let tileData = file(moveFolder + "/tiles.i32")           // 8 ints per tile: level, tile x, tile y, slot x, slot y (pixels), 3 unused
let tiles = tileData.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: max(tileData.count, 32), options: .storageModeShared)! }
let tileInts = tileData.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
var pageTable = [UInt16](repeating: 0, count: pageWidth * pageRows * 2)

func passDescriptor(_ a: MTLTexture, _ b: MTLTexture, keep: Bool) -> MTLRenderPassDescriptor {
    let rp = MTLRenderPassDescriptor()
    for (i, t) in [a, b].enumerated() {
        rp.colorAttachments[i].texture = t
        rp.colorAttachments[i].loadAction = keep ? .load : .dontCare
        rp.colorAttachments[i].storeAction = .store
    }
    return rp
}

// One frame. fill = decode this frame's new tiles first. Returns the GPU time of the whole frame in milliseconds.
func frame(_ f: Int, fill: Bool) -> Double {
    let n = fill ? counts[f] : 0
    for i in starts[f]..<(starts[f] + n) {                                          // the page table learns where the new tiles go
        let level = Int(tileInts[8 * i]), tx = Int(tileInts[8 * i + 1]), ty = Int(tileInts[8 * i + 2])
        let at = ((pageRow[level] + ty) * pageWidth + tx) * 2
        pageTable[at] = UInt16(tileInts[8 * i + 3] + 1); pageTable[at + 1] = UInt16(tileInts[8 * i + 4] + 1)
    }
    if n > 0 { page.replace(region: MTLRegionMake2D(0, 0, pageWidth, pageRows), mipmapLevel: 0, withBytes: pageTable, bytesPerRow: pageWidth * 4) }
    let cb = queue.makeCommandBuffer()!
    if n > 0 {
        let which = n <= slots ? 0 : 1                    // the small staging texture when the new tiles fit in one row
        let (stageA, stageB) = stages[which]
        let enc = cb.makeRenderCommandEncoder(descriptor: passDescriptor(stageA, stageB, keep: false))!
        enc.setRenderPipelineState(fillPipeline)
        enc.setVertexBuffer(tiles, offset: starts[f] * 32, index: 0)
        enc.setVertexBuffer(caches[which], offset: 0, index: 1)
        enc.setFragmentTexture(lat0, index: 1); enc.setFragmentTexture(rest, index: 2)
        enc.setFragmentBuffer(weights, offset: 0, index: 0); enc.setFragmentBuffer(weights, offset: 0, index: 1)
        enc.setFragmentBuffer(grids, offset: 0, index: 2)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: n)
        enc.endEncoding()
        let blit = cb.makeBlitCommandEncoder()!           // each decoded tile goes to its slot in the cache
        for j in 0..<n {
            let i = starts[f] + j, side = min(tile, size >> Int(tileInts[8 * i])) + 2
            let from = MTLOrigin(x: (j % slots) * (tile + 2), y: (j / slots) * (tile + 2), z: 0)
            let to = MTLOrigin(x: Int(tileInts[8 * i + 3]), y: Int(tileInts[8 * i + 4]), z: 0)
            for (src, dst) in [(stageA, cacheA), (stageB, cacheB)] {
                blit.copy(from: src, sourceSlice: 0, sourceLevel: 0, sourceOrigin: from, sourceSize: MTLSize(width: side, height: side, depth: 1),
                          to: dst, destinationSlice: 0, destinationLevel: 0, destinationOrigin: to)
            }
        }
        blit.endEncoding()
    }
    let enc = cb.makeRenderCommandEncoder(descriptor: passDescriptor(outA, outB, keep: false))!
    enc.setRenderPipelineState(samplePipeline)
    for (i, t) in [looks[f], page, cacheA, cacheB].enumerated() { enc.setFragmentTexture(t, index: i) }
    enc.setFragmentBuffer(cache, offset: 0, index: 2)
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
}

func dump(_ name: String) {                               // the frame on screen as (H, W, 8) bytes
    var a = [UInt8](repeating: 0, count: width * height * 4), b = a
    let region = MTLRegionMake2D(0, 0, width, height)
    outA.getBytes(&a, bytesPerRow: width * 4, from: region, mipmapLevel: 0)
    outB.getBytes(&b, bytesPerRow: width * 4, from: region, mipmapLevel: 0)
    var both = [UInt8](repeating: 0, count: width * height * 8)
    for i in 0..<(width * height) { for k in 0..<4 { both[i * 8 + k] = a[i * 4 + k]; both[i * 8 + 4 + k] = b[i * 4 + k] } }
    try! Data(both).write(to: URL(fileURLWithPath: moveFolder + "/shader_" + which + "_" + name + ".u8"))
}

// ---------------------------------------------------------------------------------------------------------------
// P15.4: the same cache as a self-contained loop. Nothing is told to it from outside any more:
//   feedback   a 240x135 pass reports which tiles the frame wants; the CPU reads it back
//   delay      what frame f asked for is decoded at the start of frame f + 1
//   budget     at most BUDGET tiles are decoded per frame, coarser levels first
//   fixed size CAPACITY slots; when full, the tile that was seen longest ago is evicted
//   fallback   a pixel whose tile is missing samples the next coarser level that is present (fsample_fallback)
// Levels 5 and up (7 tiny tiles) are decoded once at the start and never evicted.
if args.count > 5 && args[5] == "loop" {
    // P15.5: DATA_FOLDER may be a comma-separated list of 8 folders; then each repeat of the plane shows one of 8
    // materials, every material keeps its own latents, weights and page-table rows, and all share the one cache.
    let folders = folder.split(separator: ",").map(String.init), M = folders.count
    let budget = Int(args[6])!, capacity = Int(args[7])!, nLevels = meta["n_levels"] as! Int, always = 5, hold = 30
    let nTiles = pageWidth * pageRows                     // page-table entries per material; material * nTiles + entry names a tile
    var levelOf = [Int](repeating: -1, count: nTiles), txOf = levelOf, tyOf = levelOf
    var fixedTiles: [Int] = []                            // the tiles of levels 5 and up, of every material
    for k in 0..<nLevels {
        let n = max(1, (size >> k) / tile)
        for ty in 0..<n { for tx in 0..<n {
            let i = (pageRow[k] + ty) * pageWidth + tx
            levelOf[i] = k; txOf[i] = tx; tyOf[i] = ty
        } }
    }
    for m in 0..<M { for i in 0..<nTiles where levelOf[i] >= always { fixedTiles.append(m * nTiles + i) } }
    // Per material: its latents and its decoder weights.
    let lats = folders.map { texture(.r16Uint, gsize[0], gsize[0], file($0 + "/latents0.r16"), 2) }
    let rests: [MTLTexture] = folders.map { let d = file($0 + "/latents_rest.r32"); return texture(.r32Uint, restWidth, d.count / 4 / restWidth, d, 4) }
    let weightBuffers: [MTLBuffer] = folders.map { let d = file($0 + "/" + which + ".f16")
        return d.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: d.count, options: .storageModeShared)! } }
    let loopPage = texture(.rg16Uint, pageWidth, pageRows * M, nil, 4)
    c[20] = Int32(M)
    let loopConst = device.makeBuffer(bytes: c, length: 96, options: .storageModeShared)!     // for the picture
    let feedConst = device.makeBuffer(bytes: c, length: 96, options: .storageModeShared)!     // for the feedback: also holds the jitter
    let feedW = width / 8, feedH = height / 8
    let feed = texture(.rg16Uint, feedW, feedH, nil, 4, target: true)
    let feedPipeline = pipeline("vmain", "ffeedback", feedback: true), fallbackPipeline = pipeline("vmain", "fsample_fallback")
    // The image with every tile present, for comparison: the full caches written by scripts/chain_shader_bench.py,
    // side by side in one large texture (4 across), with a page table that points into it.
    let cm = meta["cache"] as! [String: Any], fw = cm["width"] as! Int, fh = cm["height"] as! Int
    let across = min(M, 4), down = (M + across - 1) / across
    let fullA = texture(.rgba8Unorm, fw * across, fh * down, nil, 4), fullB = texture(.rgba8Unorm, fw * across, fh * down, nil, 4)
    var fullTable = [UInt16](repeating: 0, count: nTiles * M * 2)
    for (m, f) in folders.enumerated() {
        let ox = (m % across) * fw, oy = (m / across) * fh
        for (t, name) in [(fullA, "_a.rgba8"), (fullB, "_b.rgba8")] {
            let d = file(f + "/cache_" + which + name)
            d.withUnsafeBytes { t.replace(region: MTLRegionMake2D(ox, oy, fw, fh), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: fw * 4) }
        }
        let own = file(f + "/cache_page.rg16").withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        for i in 0..<nTiles where own[2 * i] != 0 {
            fullTable[2 * (m * nTiles + i)] = own[2 * i] + UInt16(ox); fullTable[2 * (m * nTiles + i) + 1] = own[2 * i + 1] + UInt16(oy)
        }
    }
    let fullPage = texture(.rg16Uint, pageWidth, pageRows * M, nil, 4)
    fullPage.replace(region: MTLRegionMake2D(0, 0, pageWidth, pageRows * M), mipmapLevel: 0, withBytes: fullTable, bytesPerRow: pageWidth * 4)
    let compA = texture(.rgba8Unorm, width, height, nil, 4, target: true), compB = texture(.rgba8Unorm, width, height, nil, 4, target: true)
    let loopTiles = device.makeBuffer(length: 32 * max(budget, fixedTiles.count, 64), options: .storageModeShared)!

    var slotOf = [Int](repeating: -1, count: nTiles * M)  // where each tile sits in the cache, -1 = not present
    var lastSeen = [Int](repeating: -1000, count: nTiles * M)   // the last frame whose feedback asked for the tile
    var waiting = [Bool](repeating: false, count: nTiles * M), pending: [Int] = []
    var owner: [Int] = [], free: [Int] = []               // slot -> tile, and the unused slots
    var feedback = [UInt16](repeating: 0xFFFF, count: feedW * feedH * 2)
    func uploadPage() { loopPage.replace(region: MTLRegionMake2D(0, 0, pageWidth, pageRows * M), mipmapLevel: 0, withBytes: pageTable, bytesPerRow: pageWidth * 4) }

    // Decode `tiles` (tile, slot) into the cache: the fill pass of P15.3. One draw per material, because each
    // material has its own latents and weights; `p0` tells the shader how many tiles earlier draws placed.
    func encodeFill(_ cb: MTLCommandBuffer, _ tiles: [(Int, Int)]) {
        let list = tiles.sorted { $0.0 < $1.0 }, n = list.count
        if n == 0 { return }
        let p = loopTiles.contents().bindMemory(to: Int32.self, capacity: 8 * n)
        var starts: [Int] = []                            // the first tile of each material's group
        for (j, (t, slot)) in list.enumerated() {
            let e = t % nTiles
            if j == 0 || t / nTiles != list[j - 1].0 / nTiles { starts.append(j) }
            p[8 * j] = Int32(levelOf[e]); p[8 * j + 1] = Int32(txOf[e]); p[8 * j + 2] = Int32(tyOf[e])
            p[8 * j + 3] = Int32((slot % slots) * (tile + 2)); p[8 * j + 4] = Int32((slot / slots) * (tile + 2)); p[8 * j + 5] = Int32(starts.last!)
            pageTable[2 * t] = UInt16((slot % slots) * (tile + 2) + 1); pageTable[2 * t + 1] = UInt16((slot / slots) * (tile + 2) + 1)
        }
        let st = n <= slots ? 0 : 1
        let (stageA, stageB) = stages[st]
        let enc = cb.makeRenderCommandEncoder(descriptor: passDescriptor(stageA, stageB, keep: false))!
        enc.setRenderPipelineState(fillPipeline)
        enc.setVertexBuffer(caches[st], offset: 0, index: 1)
        enc.setFragmentBuffer(grids, offset: 0, index: 2)
        for (g, start) in starts.enumerated() {
            let end = g + 1 < starts.count ? starts[g + 1] : n, m = list[start].0 / nTiles
            enc.setVertexBuffer(loopTiles, offset: start * 32, index: 0)
            enc.setFragmentTexture(lats[m], index: 1); enc.setFragmentTexture(rests[m], index: 2)
            enc.setFragmentBuffer(weightBuffers[m], offset: 0, index: 0); enc.setFragmentBuffer(weightBuffers[m], offset: 0, index: 1)
            enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: end - start)
        }
        enc.endEncoding()
        let blit = cb.makeBlitCommandEncoder()!
        for (j, (t, slot)) in list.enumerated() {
            let side = min(tile, size >> levelOf[t % nTiles]) + 2
            let from = MTLOrigin(x: (j % slots) * (tile + 2), y: (j / slots) * (tile + 2), z: 0)
            let to = MTLOrigin(x: (slot % slots) * (tile + 2), y: (slot / slots) * (tile + 2), z: 0)
            for (src, dst) in [(stageA, cacheA), (stageB, cacheB)] {
                blit.copy(from: src, sourceSlice: 0, sourceLevel: 0, sourceOrigin: from, sourceSize: MTLSize(width: side, height: side, depth: 1),
                          to: dst, destinationSlice: 0, destinationLevel: 0, destinationOrigin: to)
            }
        }
        blit.endEncoding()
    }
    func encodeScreen(_ cb: MTLCommandBuffer, _ a: MTLTexture, _ b: MTLTexture, _ textures: [MTLTexture]) {
        let enc = cb.makeRenderCommandEncoder(descriptor: passDescriptor(a, b, keep: false))!
        enc.setRenderPipelineState(fallbackPipeline)
        for (i, t) in textures.enumerated() { enc.setFragmentTexture(t, index: i) }
        enc.setFragmentBuffer(loopConst, offset: 0, index: 2)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }
    func reset() {                                         // an empty cache holding only the always-present small levels
        slotOf = [Int](repeating: -1, count: nTiles * M); lastSeen = [Int](repeating: -1000, count: nTiles * M)
        waiting = [Bool](repeating: false, count: nTiles * M); pending = []
        pageTable = [UInt16](repeating: 0, count: nTiles * M * 2)
        feedback = [UInt16](repeating: 0xFFFF, count: feedW * feedH * 2)
        owner = [Int](repeating: -1, count: capacity + fixedTiles.count)
        free = Array((fixedTiles.count..<(capacity + fixedTiles.count)).reversed())
        var list: [(Int, Int)] = []
        for (j, t) in fixedTiles.enumerated() { slotOf[t] = j; owner[j] = t; list.append((t, j)) }
        let cb = queue.makeCommandBuffer()!
        encodeFill(cb, list)
        cb.commit(); cb.waitUntilCompleted()
        uploadPage()
    }
    // One frame of the loop. f counts frames; lookIndex is the camera. Returns GPU ms, CPU ms, tiles decoded, tiles still waiting, tiles evicted.
    func step(_ f: Int, _ lookIndex: Int) -> (Double, Double, Int, Int, Int) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        for v in feedback where v != 0xFFFF {              // 1. what the previous frame asked for
            let t = Int(v >> 13) * nTiles + (pageRow[Int((v >> 10) & 7)] + Int((v >> 5) & 31)) * pageWidth + Int(v & 31)
            lastSeen[t] = f - 1
            if slotOf[t] < 0 && !waiting[t] { waiting[t] = true; pending.append(t) }
        }
        pending.sort { levelOf[$0 % nTiles] > levelOf[$1 % nTiles] }          // 2. coarser levels first, at most `budget` tiles
        var list: [(Int, Int)] = [], keep: [Int] = [], evicted = 0
        for t in pending {
            if lastSeen[t] < f - 8 { waiting[t] = false; continue }           // nobody has asked for it lately: forget it
            if list.count >= budget { keep.append(t); continue }
            var slot = free.popLast() ?? -1
            if slot < 0 {                                  // the cache is full: evict the tile seen longest ago, unless all are in use
                var victim = -1
                for s in fixedTiles.count..<owner.count where lastSeen[owner[s]] < f - 1 && (victim < 0 || lastSeen[owner[s]] < lastSeen[owner[victim]]) { victim = s }
                if victim < 0 { keep.append(t); continue }
                let old = owner[victim]
                slotOf[old] = -1; pageTable[2 * old] = 0; pageTable[2 * old + 1] = 0
                slot = victim; evicted += 1
            }
            slotOf[t] = slot; owner[slot] = t; waiting[t] = false
            list.append((t, slot))
        }
        pending = keep
        let cb = queue.makeCommandBuffer()!
        encodeFill(cb, list)                               // also writes the new tiles into the page table
        if !list.isEmpty || evicted > 0 { uploadPage() }
        feedConst.contents().storeBytes(of: Int32((f * 37) % 64), toByteOffset: 76, as: Int32.self)   // this frame's jitter
        let t1 = DispatchTime.now().uptimeNanoseconds
        encodeScreen(cb, outA, outB, [looks[lookIndex], loopPage, cacheA, cacheB])                    // 3. the picture
        let rp = MTLRenderPassDescriptor()                                                             // 4. the feedback for the next frame
        rp.colorAttachments[0].texture = feed; rp.colorAttachments[0].loadAction = .dontCare; rp.colorAttachments[0].storeAction = .store
        let enc = cb.makeRenderCommandEncoder(descriptor: rp)!
        enc.setRenderPipelineState(feedPipeline)
        enc.setFragmentTexture(looks[lookIndex], index: 0)
        enc.setFragmentBuffer(feedConst, offset: 0, index: 2)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        let t2 = DispatchTime.now().uptimeNanoseconds
        feed.getBytes(&feedback, bytesPerRow: feedW * 4, from: MTLRegionMake2D(0, 0, feedW, feedH), mipmapLevel: 0)
        let t3 = DispatchTime.now().uptimeNanoseconds
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1000.0, Double(t1 - t0 + t3 - t2) / 1e6, list.count, pending.count, evicted)
    }
    func look(_ f: Int) -> Int { return min(f, frames - 1) }                  // after the move the camera holds still for `hold` frames
    let total = frames + hold
    // Timing: `repeats` runs from an empty cache, nothing read back but the small feedback image.
    var gpu = [[Double]](repeating: [], count: total), cpu = gpu
    var decoded = [Int](repeating: 0, count: total), backlog = decoded, evictions = decoded
    for _ in 0..<repeats {
        reset()
        for _ in 0..<300 { let cb = queue.makeCommandBuffer()!; encodeScreen(cb, outA, outB, [looks[0], loopPage, cacheA, cacheB]); cb.commit(); cb.waitUntilCompleted() }
        for f in 0..<total {
            let (g, cms, n, b, e) = step(f, look(f))
            gpu[f].append(g); cpu[f].append(cms); decoded[f] = n; backlog[f] = b; evictions[f] = e
        }
    }
    // Quality: the same run once more (the loop is deterministic), each frame compared with the image that has every tile.
    var psnr = [Double](repeating: 0, count: total), differs = psnr
    var a = [UInt8](repeating: 0, count: width * height * 4), b = a, ca = a, cb2 = a
    let region = MTLRegionMake2D(0, 0, width, height)
    reset()
    for f in 0..<total {
        _ = step(f, look(f))
        let cb = queue.makeCommandBuffer()!
        encodeScreen(cb, compA, compB, [looks[look(f)], fullPage, fullA, fullB])
        cb.commit(); cb.waitUntilCompleted()
        outA.getBytes(&a, bytesPerRow: width * 4, from: region, mipmapLevel: 0); outB.getBytes(&b, bytesPerRow: width * 4, from: region, mipmapLevel: 0)
        compA.getBytes(&ca, bytesPerRow: width * 4, from: region, mipmapLevel: 0); compB.getBytes(&cb2, bytesPerRow: width * 4, from: region, mipmapLevel: 0)
        var sum = 0.0, bad = 0
        for i in 0..<(width * height) {
            var worst = 0
            for k in 0..<4 {
                let d1 = abs(Int(a[4 * i + k]) - Int(ca[4 * i + k])), d2 = abs(Int(b[4 * i + k]) - Int(cb2[4 * i + k]))
                sum += Double(d1 * d1 + d2 * d2); worst = max(worst, d1, d2)
            }
            if worst > 1 { bad += 1 }
        }
        let shown = Double(demo["pixels_showing_the_plane"] as! Int)
        psnr[f] = sum == 0 ? 99.0 : 10.0 * log10(255.0 * 255.0 * shown * 8.0 / sum)      // over the pixels that show the material
        differs[f] = Double(bad) / shown
        if f == total - 1 { dump("loop_last") }
        if args.count > 8 && args[8].split(separator: ",").contains(Substring(String(f))) { dump(String(format: "loop_f%03d", f)) }   // frames for a figure
    }
    func med(_ v: [Double]) -> Double { let s = v.sorted(); return s[s.count / 2] }
    func list<T>(_ v: [T], _ format: String) -> String { return "[" + v.map { String(format: format, $0 as! CVarArg) }.joined(separator: ", ") + "]" }
    print("{\"which\": \"\(which)\", \"repeats\": \(repeats), \"device\": \"\(device.name)\", \"budget\": \(budget), \"capacity\": \(capacity), \"hold\": \(hold), \"materials\": \(M), " +
          "\"gpu_ms\": \(list(gpu.map(med), "%.4f")), \"cpu_ms\": \(list(cpu.map(med), "%.4f")), \"decoded\": \(list(decoded, "%d")), " +
          "\"backlog\": \(list(backlog, "%d")), \"evicted\": \(list(evictions, "%d")), \"psnr_vs_complete\": \(list(psnr, "%.2f")), \"share_differs\": \(list(differs, "%.5f"))}")
    exit(0)
}

// Each repeat: start from an empty cache and walk the path once with filling (the real cost), then once more with
// everything already cached (the cost of sampling alone).
var withFill = [[Double]](repeating: [], count: frames), sampleOnly = withFill
for r in 0..<repeats {
    for _ in 0..<300 { _ = frame(0, fill: false) }        // warm up: a busy GPU, as in a game that renders the rest of its frame
    pageTable = [UInt16](repeating: 0, count: pageWidth * pageRows * 2)
    for f in 0..<frames {
        withFill[f].append(frame(f, fill: true))
        if r == 0 && (f == 0 || f == frames - 1) { dump(f == 0 ? "first" : "last") }
    }
    for f in 0..<frames { sampleOnly[f].append(frame(f, fill: false)) }
}
func median(_ v: [Double]) -> Double { let s = v.sorted(); return s[s.count / 2] }
let a = withFill.map { String(format: "%.4f", median($0)) }.joined(separator: ", ")
let b = sampleOnly.map { String(format: "%.4f", median($0)) }.joined(separator: ", ")
print("{\"which\": \"\(which)\", \"repeats\": \(repeats), \"device\": \"\(device.name)\", \"ms_with_fill\": [\(a)], \"ms_sample_only\": [\(b)]}")
