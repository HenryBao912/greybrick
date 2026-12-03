// Stage 2 on a phone: the texel cache as a self-contained loop. The same loop as shader/cache_demo.swift (P15.4):
//   feedback   a pass at 1/8 resolution reports which tiles the frame wants; the CPU reads it back
//   delay      what frame f asked for is decoded at the start of frame f + 1
//   budget     at most `budget` tiles are decoded per frame, coarser levels first
//   fixed size `capacity` slots; when full, the tile that was seen longest ago is evicted
//   fallback   a pixel whose tile is missing samples the next coarser level that is present
// Levels 5 and up (7 tiny tiles) are decoded once at the start and never evicted.
//
// Three things differ from the Mac prototype, because a phone app cannot ship its 2 GB of lookups per move:
//   1. The per-pixel lookup (u, v, mip level, hit) of the ground-plane view is computed here (PlaneView.base),
//      with the arithmetic of scripts/render_plane.py, and kept as ONE texture for frame 0.
//   2. The camera move of scripts/cache_demo.py (a turn and a step forward) is applied in the shader from three
//      constants per frame, instead of being baked into one lookup texture per frame.
//   3. The image with every tile present, which each frame is compared with, is decoded on this GPU at the start
//      instead of being loaded from files. The last frame is also checked against the view computed in Python.
// The cache texture holds exactly capacity + 7 slots (the Mac prototype allocated a square of 38 x 38 slots).
import Foundation
import Metal

let cacheShaderSource = """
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
struct Cam { float c; float s; float dv; float pad; };   // this frame's camera: cosine and sine of the turn, texels moved forward

static inline float tri(float t) { return 2.0 * fabs(2.0 * (t - floor(t)) - 1.0) - 1.0; }
static inline REAL4 hard_gelu4(REAL4 x) { return x * clamp(x / 3.0 + 0.5, 0.0, 1.0); }

// The lookup of one screen pixel in this frame: frame 0's lookup, turned and moved as scripts/cache_demo.py does.
static inline float4 lookup(texture2d<float> look, uint2 p, constant Cam& cam) {
    float4 q = look.read(p);                              // u, v (level-0 texels), mip level, hit
    return float4(q.x * cam.c - q.y * cam.s, q.x * cam.s + q.y * cam.c + cam.dv, q.z, q.w);
}

// One texel (t) of mip level k. The same steps as MipCodec.features and the MLP (copied from shader/chain_bench.swift).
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

// The fill pass. One instance per new tile: a square of (tile + 2)^2 pixels in the staging texture, tiles side by side.
vertex TOut vtile(uint vid [[vertex_id]], uint iid [[instance_id]], const device Tile* tiles [[buffer(0)]], constant Cache& c [[buffer(1)]]) {
    Tile t = tiles[iid];
    int size = c.size0 >> t.level, tile = min(c.tile, size);
    uint i = iid + uint(t.p0);                            // the i-th new tile of this frame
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

vertex VOut vmain(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

// With several materials in view, each repeat of the plane shows one of them. One material: always 0.
static inline int material_of(float2 uv, constant Cache& c) {
    return (int(floor(uv.x / float(c.size0))) + 3 * int(floor(uv.y / float(c.size0)))) & (c.materials - 1);
}

// The picture. Every pixel: look up its tile in the page table, then one hardware bilinear sample of the cache per
// level; two levels blended = trilinear. No decoder runs here. If a tile is not in the cache (page table entry 0),
// use the next coarser level that is. Levels 5 and up are always in the cache, so the search always ends.
fragment FOut fsample_fallback(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], texture2d<ushort> page [[texture(1)]],
                               texture2d<float> cache_a [[texture(2)]], texture2d<float> cache_b [[texture(3)]],
                               constant Cache& c [[buffer(2)]], constant Cam& cam [[buffer(3)]]) {
    constexpr sampler smp(filter::linear, mip_filter::none, address::clamp_to_edge);
    float4 q = lookup(look, uint2(in.pos.xy), cam);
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
            float2 t = q.xy / float(1 << k);              // position in level-k texels; the texture repeats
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

// The feedback pass, drawn at 1/8 resolution. Each pixel reports which tile the screen pixel at (8 x + jitter)
// wants on the two levels of its trilinear lookup, packed as material << 13 | level << 10 | tile y << 5 | tile x.
// 0xFFFF = nothing wanted (levels 5 and up are always present and never asked for). The jitter changes every
// frame, so over 64 frames every screen pixel is asked once.
struct Feed { uint4 v [[color(0)]]; };
fragment Feed ffeedback(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], constant Cache& c [[buffer(2)]], constant Cam& cam [[buffer(3)]]) {
    float4 q = lookup(look, uint2(in.pos.xy) * 8u + uint2(c.jitter & 7, c.jitter >> 3), cam);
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

// Baseline on the same view: three ASTC textures with mip chains, each sampled once with hardware trilinear
// filtering at the same level (as fastc in shader/chain_bench.swift).
fragment FOut fastc(VOut in [[stage_in]], texture2d<float> look [[texture(0)]], texture2d<float> color [[texture(1)]],
                    texture2d<float> normal [[texture(2)]], texture2d<float> packed [[texture(3)]], constant Cam& cam [[buffer(3)]]) {
    constexpr sampler smp(filter::linear, mip_filter::linear, address::repeat);
    float4 q = lookup(look, uint2(in.pos.xy), cam);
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

/// The ground-plane view of scripts/render_plane.py, with the constants scripts/cache_demo.py sets.
public enum PlaneView {
    static let fovDeg = 60.0, cameraHeight = 1.0, pitchDeg = 25.0

    /// Per screen pixel of frame 0: u, v (level-0 texels), mip level, hit (1 or 0). The arithmetic of plane_lookup,
    /// in 64-bit floats and in the same order, then rounded to 32-bit floats as the export does.
    public static func base(width W: Int, height H: Int, size: Int, worldTile: Double) -> [Float] {
        let half = tan(fovDeg * (Double.pi / 180.0) / 2)
        let p = pitchDeg * (Double.pi / 180.0)
        var u = [Double](repeating: 0, count: W * H), v = u
        var hit = [Bool](repeating: false, count: H)          // the same for every pixel of a row
        var sx = [Double](repeating: 0, count: W)
        for x in 0..<W { sx[x] = ((Double(x) + 0.5) / Double(W) * 2 - 1) * half * Double(W) / Double(H) }
        for y in 0..<H {
            let sy = (1 - (Double(y) + 0.5) / Double(H) * 2) * half
            let dy = cos(p) + sy * sin(p), dz = -sin(p) + sy * cos(p)
            hit[y] = dz < -1e-6
            let t = hit[y] ? -cameraHeight / dz : 0.0
            for x in 0..<W {
                u[y * W + x] = sx[x] * t / worldTile * Double(size)
                v[y * W + x] = dy * t / worldTile * Double(size)
            }
        }
        // Texels covered by one pixel step: the larger of the two screen directions (numpy.gradient: central
        // differences inside, one-sided at the edge).
        func gx(_ f: [Double], _ x: Int, _ y: Int) -> Double {
            let r = y * W
            return x == 0 ? f[r + 1] - f[r] : x == W - 1 ? f[r + W - 1] - f[r + W - 2] : (f[r + x + 1] - f[r + x - 1]) / 2.0
        }
        func gy(_ f: [Double], _ x: Int, _ y: Int) -> Double {
            return y == 0 ? f[W + x] - f[x] : y == H - 1 ? f[(H - 1) * W + x] - f[(H - 2) * W + x] : (f[(y + 1) * W + x] - f[(y - 1) * W + x]) / 2.0
        }
        var out = [Float](repeating: 0, count: W * H * 4)
        for y in 0..<H {
            for x in 0..<W {
                let i = y * W + x
                let du = hypot(gx(u, x, y), gx(v, x, y)), dv = hypot(gy(u, x, y), gy(v, x, y))
                let lod = log2(max(max(du, dv), 1e-9))
                out[4 * i] = Float(u[i]); out[4 * i + 1] = Float(v[i])
                out[4 * i + 2] = hit[y] ? Float(lod) : 0; out[4 * i + 3] = hit[y] ? 1 : 0
            }
        }
        return out
    }

    /// The camera of frame f of a move, as scripts/cache_demo.py: cosine and sine of the turn, texels moved forward.
    public static func camera(speed: Double, turn: Double, frame f: Int, fps: Int, texelsPerM: Double) -> (c: Double, s: Double, dv: Double) {
        let yaw = turn * (Double.pi / 180.0) * Double(f) / Double(fps)
        return (cos(yaw), sin(yaw), speed * texelsPerM * Double(f) / Double(fps))
    }
}

func medianOfSorted(_ v: [Double]) -> Double {                 // as numpy.median: the mean of the two middle values
    let s = v.sorted()
    return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
}

/// Frames before the timed ones of each repeat: of the pass itself in the alone state, with the load pass in the loaded state.
let warmUpAlone = 300, warmUpLoaded = 30

public final class CacheBench {
    let gpu: Gpu
    let folder: URL
    let meta: [String: Any]
    let size: Int, width: Int, height: Int, nLevels: Int, tile: Int, slots: Int, budget: Int, capacity: Int, rowsStep: Int, fps: Int
    let worldTile: Double, texelsPerM: Double
    let moves: [(name: String, speed: Double, turn: Double)]
    let baseLook: [Float]
    let shown: Int                                           // pixels that show the plane
    let look: MTLTexture
    let outA: MTLTexture, outB: MTLTexture

    public init(gpu: Gpu, folder: URL) throws {
        self.gpu = gpu
        self.folder = folder
        let m = try readJSON(folder.appendingPathComponent("meta.json"))
        meta = m
        func int(_ k: String) -> Int { return m[k] as! Int }
        size = int("size"); width = int("width"); height = int("height"); nLevels = int("n_levels"); tile = int("tile")
        slots = int("slots"); budget = int("budget"); capacity = int("capacity"); rowsStep = int("rows_step"); fps = int("fps")
        worldTile = (m["world_tile"] as! NSNumber).doubleValue
        texelsPerM = (m["texels_per_m"] as! NSNumber).doubleValue
        moves = (m["moves"] as! [[String: Any]]).map { ($0["name"] as! String, ($0["metres_per_second"] as! NSNumber).doubleValue,
                                                      ($0["degrees_per_second"] as! NSNumber).doubleValue) }
        let w = int("width"), h = int("height")
        let base = PlaneView.base(width: w, height: h, size: int("size"), worldTile: (m["world_tile"] as! NSNumber).doubleValue)
        var n = 0
        for i in 0..<(w * h) where base[4 * i + 3] > 0.5 { n += 1 }
        baseLook = base
        shown = n
        look = gpu.texture(.rgba32Float, w, h, base.withUnsafeBufferPointer { Data(buffer: $0) }, 16)
        outA = gpu.texture(.rgba8Unorm, w, h, nil, 4, target: true)
        outB = gpu.texture(.rgba8Unorm, w, h, nil, 4, target: true)
    }

    /// The three constants of every frame of a move, as the shader reads them (32-bit floats).
    func cameras(_ move: (name: String, speed: Double, turn: Double)) -> [[Float]] {
        return (0...fps).map { f in
            let c = PlaneView.camera(speed: move.speed, turn: move.turn, frame: f, fps: fps, texelsPerM: texelsPerM)
            return [Float(c.c), Float(c.s), Float(c.dv), 0]
        }
    }

    /// The lookups this code gives the shader against the ones scripts/cache_demo.py exported (EXPORT/MOVE/look_NNN.f32),
    /// every frame of every move. The shader's arithmetic is repeated here on the CPU in 32-bit floats.
    public func compareLookups(with export: URL) throws -> [Record] {
        var records: [Record] = []
        for move in moves {
            var maxU = 0.0, maxV = 0.0, maxLod = 0.0, maxAtLevel = 0.0, hitDiffers = 0, frames = 0
            for (f, cam) in cameras(move).enumerated() {
                let file = try readFile(export.appendingPathComponent(move.name).appendingPathComponent(String(format: "look_%03d.f32", f)))
                guard file.count == width * height * 16 else { throw BenchError("wrong size: look_\(f) of " + move.name) }
                file.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    let py = raw.bindMemory(to: Float.self)
                    baseLook.withUnsafeBufferPointer { q in
                        for i in 0..<(width * height) {
                            let hit = q[4 * i + 3] > 0.5
                            if hit != (py[4 * i + 3] > 0.5) { hitDiffers += 1; continue }
                            if !hit { continue }
                            let u = q[4 * i] * cam[0] - q[4 * i + 1] * cam[1], v = q[4 * i] * cam[1] + q[4 * i + 1] * cam[0] + cam[2]
                            let du = Double(abs(u - py[4 * i])), dv = Double(abs(v - py[4 * i + 1]))
                            maxU = max(maxU, du); maxV = max(maxV, dv)
                            maxLod = max(maxLod, Double(abs(q[4 * i + 2] - py[4 * i + 2])))
                            let level = max(0.0, floor(Double(py[4 * i + 2])))       // in texels of the pixel's own mip level
                            maxAtLevel = max(maxAtLevel, max(du, dv) / pow(2.0, level))
                        }
                    }
                }
                frames += 1
            }
            records.append(["name": "phone_lookups_" + move.name, "move": move.name, "frames": frames, "pixels_per_frame": width * height,
                            "pixels_showing_the_plane": shown, "pixels_where_hit_differs": hitDiffers,
                            "max_abs_diff_u_level0_texels": maxU, "max_abs_diff_v_level0_texels": maxV,
                            "max_abs_diff_in_texels_of_the_pixels_level": maxAtLevel, "max_abs_diff_mip_level": maxLod])
        }
        return records
    }

    /// Every decoder on every move, then ASTC on every move. One record per run.
    public func run(repeats: Int = 5, dump: URL? = nil, progress: (String) -> Void = { _ in }) throws -> [Record] {
        var records: [Record] = []
        for dec in meta["decoders"] as! [[String: Any]] {
            let loop = try CacheLoop(self, which: dec["which"] as! String, label: dec["label"] as! String, hidden: dec["hidden"] as! Int)
            for move in moves {
                progress("texel cache, \(dec["label"] as! String), \(move.name)")
                records.append(try loop.run(move, repeats: repeats, dump: dump))
            }
        }
        for move in moves {
            progress("ASTC, \(move.name)")
            records.append(try runAstc(move, repeats: repeats))
        }
        return records
    }

    /// ASTC on every move, without the texel cache runs.
    public func runAstcOnly(repeats: Int = 5) throws -> [Record] {
        return try moves.map { try runAstc($0, repeats: repeats) }
    }

    func cameraBuffers(_ move: (name: String, speed: Double, turn: Double)) -> [MTLBuffer] {
        return cameras(move).map { c in gpu.device.makeBuffer(bytes: c, length: 16, options: .storageModeShared)! }
    }

    func pipeline(_ library: MTLLibrary, _ vertex: String, _ fragment: String, feedback: Bool = false) throws -> MTLRenderPipelineState {
        let pd = MTLRenderPipelineDescriptor()
        pd.vertexFunction = library.makeFunction(name: vertex)
        pd.fragmentFunction = library.makeFunction(name: fragment)
        pd.colorAttachments[0].pixelFormat = feedback ? .rg16Uint : .rgba8Unorm
        if !feedback { pd.colorAttachments[1].pixelFormat = .rgba8Unorm }
        return try gpu.device.makeRenderPipelineState(descriptor: pd)
    }

    func pass(_ a: MTLTexture, _ b: MTLTexture) -> MTLRenderPassDescriptor {
        let rp = MTLRenderPassDescriptor()
        for (i, t) in [a, b].enumerated() {
            rp.colorAttachments[i].texture = t
            rp.colorAttachments[i].loadAction = .dontCare
            rp.colorAttachments[i].storeAction = .store
        }
        return rp
    }

    /// ASTC with hardware trilinear filtering on the same view and the same camera moves: the sampling cost to compare with.
    func runAstc(_ move: (name: String, speed: Double, turn: Double), repeats: Int) throws -> Record {
        let library = try gpu.library(cacheShaderSource, ["HID": NSNumber(value: 16), "IN": NSNumber(value: meta["in_dim"] as! Int),
                                                          "REAL": "half" as NSString, "REAL4": "half4" as NSString])
        let astcPipeline = try pipeline(library, "vmain", "fastc")
        var textures = [look], blocks: [String] = []
        for entry in meta["astc"] as! [[String: Any]] {
            let files = try (entry["files"] as! [String]).map { try readFile(folder.appendingPathComponent($0)) }
            textures.append(try gpu.astc(entry["block"] as! String, size, files))
            blocks.append(entry["block"] as! String)
        }
        let cams = cameraBuffers(move)
        func frame(_ f: Int, _ load: LoadPass?) throws -> Double {
            let cb = gpu.queue.makeCommandBuffer()!
            let enc = cb.makeRenderCommandEncoder(descriptor: pass(outA, outB))!
            enc.setRenderPipelineState(astcPipeline)
            for (i, t) in textures.enumerated() { enc.setFragmentTexture(t, index: i) }
            enc.setFragmentBuffer(cams[f], offset: 0, index: 3)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
            return try finish(cb, after: load)
        }
        let before = thermalName()
        // Both states (see Support.swift). Alone: a pause, then 300 frames of the pass itself before each repeat.
        // Loaded: the load pass before every frame, so 30 frames are enough to settle.
        func timed(_ load: LoadPass?) throws -> [[Double]] {
            var times = [[Double]](repeating: [], count: cams.count)
            if load == nil { idlePause() }
            for _ in 0..<repeats {
                for _ in 0..<(load == nil ? warmUpAlone : warmUpLoaded) { _ = try frame(0, load) }
                for f in 0..<cams.count { times[f].append(try frame(f, load)) }
            }
            return times
        }
        let load = try gpu.load()
        let alone = try timed(nil), loaded = try timed(load)
        let perFrame = alone.map(median), perFrameLoaded = loaded.map(median)
        var rec: Record = ["method": "astc_shader", "name": "phone_cache_astc_" + move.name, "material": meta["material"] as! String,
                           "resolution": size, "device": "Metal, " + gpu.device.name, "move": move.name, "repeats": repeats,
                           "mip": "full chain, hardware trilinear, three ASTC textures, \(width)x\(height); lookups computed on the device",
                           "astc_blocks": blocks, "frames_of_move": cams.count, "gpu_ms": perFrame, "gpu_ms_per_frame": mean(perFrame),
                           "gpu_ms_min": perFrame.min()!, "gpu_ms_max": perFrame.max()!, "decodes_per_pixel": 0,
                           "gpu_ms_fastest_per_frame": mean(alone.map { $0.min()! }),
                           "repeats_loaded": repeats, "gpu_ms_loaded": perFrameLoaded, "gpu_ms_per_frame_loaded": mean(perFrameLoaded),
                           "gpu_ms_min_loaded": perFrameLoaded.min()!, "gpu_ms_max_loaded": perFrameLoaded.max()!,
                           "gpu_ms_fastest_per_frame_loaded": mean(loaded.map { $0.min()! }),
                           "warm_up_frames": warmUpAlone, "warm_up_frames_loaded": warmUpLoaded,
                           "load_pass": load.info, "idle_pause_s": idlePauseSeconds, "states": statesNote,
                           "share_of_pixels_showing_the_material": Double(shown) / Double(width * height),
                           "thermal_before": before, "thermal_after": thermalName()]
        rec.merge(environment(gpu.device)) { $1 }
        return rec
    }
}

/// What the loop remembers from frame to frame. A struct, so that a frame can work on a local copy: the per-pixel
/// feedback loop below then runs without the access checks that properties of a class carry.
struct LoopState {
    var pageTable: [UInt16] = [], slotOf: [Int] = [], lastSeen: [Int] = [], waiting: [Bool] = [], pending: [Int] = []
    var owner: [Int] = [], free: [Int] = []                   // slot -> tile, and the unused slots
    var feedback: [UInt16] = []
}

/// One decoder's cache: its pipelines, textures and the state of the loop.
final class CacheLoop {
    let b: CacheBench
    let gpu: Gpu
    let which: String, label: String
    let size: Int, tile: Int, slots: Int, nLevels: Int, width: Int, height: Int, fps: Int
    let always = 5, hold = 30
    let pageWidth: Int, pageRows: Int, pageRow: [Int], nTiles: Int
    var levelOf: [Int], txOf: [Int], tyOf: [Int]
    var fixedTiles: [Int] = [], allTiles: [Int] = []
    let fillPipeline: MTLRenderPipelineState, picturePipeline: MTLRenderPipelineState, feedPipeline: MTLRenderPipelineState
    let lat0: MTLTexture, rest: MTLTexture, weights: MTLBuffer, grids: MTLBuffer
    let page: MTLTexture, cacheA: MTLTexture, cacheB: MTLTexture
    let fullPage: MTLTexture, fullA: MTLTexture, fullB: MTLTexture
    let stages: [(MTLTexture, MTLTexture)], stageConst: [MTLBuffer], stageTiles: [Int]
    let pictureConst: MTLBuffer, feedConst: MTLBuffer
    let compA: MTLTexture, compB: MTLTexture, feed: MTLTexture
    let feedW: Int, feedH: Int
    let tileBuffer: MTLBuffer

    var state = LoopState()

    init(_ bench: CacheBench, which: String, label: String, hidden: Int) throws {
        b = bench; gpu = bench.gpu; self.which = which; self.label = label
        size = bench.size; tile = bench.tile; slots = bench.slots; nLevels = bench.nLevels; width = bench.width; height = bench.height; fps = bench.fps
        let meta = bench.meta, folder = bench.folder
        let counts = (0..<nLevels).map { max(1, (bench.size >> $0) / bench.tile) }       // tiles per axis on each level
        pageRow = (0..<nLevels).map { counts[0..<$0].reduce(0, +) }
        pageWidth = counts[0]; pageRows = counts.reduce(0, +); nTiles = pageWidth * pageRows
        levelOf = [Int](repeating: -1, count: nTiles); txOf = levelOf; tyOf = levelOf
        for k in 0..<nLevels {
            for ty in 0..<counts[k] { for tx in 0..<counts[k] {
                let i = (pageRow[k] + ty) * pageWidth + tx
                levelOf[i] = k; txOf[i] = tx; tyOf[i] = ty
                allTiles.append(i)
                if k >= always { fixedTiles.append(i) }
            } }
        }
        let library = try gpu.library(cacheShaderSource, ["HID": NSNumber(value: hidden), "IN": NSNumber(value: meta["in_dim"] as! Int),
                                                          "REAL": "half" as NSString, "REAL4": "half4" as NSString])
        fillPipeline = try bench.pipeline(library, "vtile", "ftile")
        picturePipeline = try bench.pipeline(library, "vmain", "fsample_fallback")
        feedPipeline = try bench.pipeline(library, "vmain", "ffeedback", feedback: true)

        let gsize = meta["gsize"] as! [Int], goff = meta["goff"] as! [Int], restWidth = meta["rest_width"] as! Int
        lat0 = gpu.texture(.r16Uint, gsize[0], gsize[0], try readFile(folder.appendingPathComponent("latents0.r16")), 2)
        let restData = try readFile(folder.appendingPathComponent("latents_rest.r32"))
        rest = gpu.texture(.r32Uint, restWidth, restData.count / 4 / restWidth, restData, 4)
        weights = gpu.buffer(try readFile(folder.appendingPathComponent((which) + ".f16")))
        var g = [Int32](repeating: 0, count: 20)             // the Grids struct
        g[0] = Int32(size); g[1] = Int32(nLevels); g[2] = Int32(restWidth)
        for i in 0..<gsize.count { g[4 + i] = Int32(gsize[i]); g[12 + i] = Int32(goff[i]) }
        grids = gpu.device.makeBuffer(bytes: g, length: 80, options: .storageModeShared)!

        let atlas = slots * (tile + 2)                       // the width of the cache and of the staging textures
        func rows(_ n: Int) -> Int { return (n + bench.slots - 1) / bench.slots }
        let cacheRows = rows(bench.capacity + fixedTiles.count), fullRows = rows(allTiles.count)
        page = gpu.texture(.rg16Uint, pageWidth, pageRows, nil, 4)
        cacheA = gpu.texture(.rgba8Unorm, atlas, cacheRows * (tile + 2), nil, 4, target: true)
        cacheB = gpu.texture(.rgba8Unorm, atlas, cacheRows * (tile + 2), nil, 4, target: true)
        fullPage = gpu.texture(.rg16Uint, pageWidth, pageRows, nil, 4)
        fullA = gpu.texture(.rgba8Unorm, atlas, fullRows * (tile + 2), nil, 4, target: true)
        fullB = gpu.texture(.rgba8Unorm, atlas, fullRows * (tile + 2), nil, 4, target: true)
        // Two staging textures: one row of slots for an ordinary frame, and a tall one for the start. A render pass
        // writes out its whole target, so a small target keeps the fixed cost of the fill pass small.
        stageTiles = [slots, 10 * slots]
        var c = [Int32](repeating: 0, count: 24)             // the Cache struct
        c[0] = Int32(size); c[1] = Int32(nLevels); c[2] = Int32(tile); c[3] = Int32(pageWidth); c[16] = Int32(atlas)
        c[17] = Int32(slots); c[20] = 1; c[21] = Int32(pageRows)
        for i in 0..<pageRow.count { c[4 + i] = Int32(pageRow[i]) }
        var st: [(MTLTexture, MTLTexture)] = [], sc: [MTLBuffer] = []
        for n in stageTiles {
            let h = rows(n) * (tile + 2)
            st.append((gpu.texture(.rgba8Unorm, atlas, h, nil, 4, target: true), gpu.texture(.rgba8Unorm, atlas, h, nil, 4, target: true)))
            c[18] = Int32(h)
            sc.append(gpu.device.makeBuffer(bytes: c, length: 96, options: .storageModeShared)!)
        }
        stages = st; stageConst = sc
        pictureConst = gpu.device.makeBuffer(bytes: c, length: 96, options: .storageModeShared)!
        feedConst = gpu.device.makeBuffer(bytes: c, length: 96, options: .storageModeShared)!     // also holds the jitter
        compA = gpu.texture(.rgba8Unorm, width, height, nil, 4, target: true)
        compB = gpu.texture(.rgba8Unorm, width, height, nil, 4, target: true)
        feedW = width / 8; feedH = height / 8
        feed = gpu.texture(.rg16Uint, feedW, feedH, nil, 4, target: true)
        tileBuffer = gpu.device.makeBuffer(length: 32 * stageTiles[1], options: .storageModeShared)!

        try buildComplete()
    }

    func upload(_ texture: MTLTexture, _ table: [UInt16]) {
        texture.replace(region: MTLRegionMake2D(0, 0, pageWidth, pageRows), mipmapLevel: 0, withBytes: table, bytesPerRow: pageWidth * 4)
    }

    /// Decode `list` (tile, slot) into a cache: one square per tile in the staging texture, then one copy per tile
    /// to its slot. Also writes the tiles' places into `table`.
    func encodeFill(_ cb: MTLCommandBuffer, _ list: [(Int, Int)], _ a: MTLTexture, _ bTex: MTLTexture, _ table: inout [UInt16]) {
        let n = list.count
        if n == 0 { return }
        precondition(n <= stageTiles[1], "more tiles than the staging texture holds")
        let p = tileBuffer.contents().bindMemory(to: Int32.self, capacity: 8 * n)
        for (j, (t, slot)) in list.enumerated() {
            let sx = (slot % slots) * (tile + 2), sy = (slot / slots) * (tile + 2)
            p[8 * j] = Int32(levelOf[t]); p[8 * j + 1] = Int32(txOf[t]); p[8 * j + 2] = Int32(tyOf[t])
            p[8 * j + 3] = Int32(sx); p[8 * j + 4] = Int32(sy); p[8 * j + 5] = 0; p[8 * j + 6] = 0; p[8 * j + 7] = 0
            table[2 * t] = UInt16(sx + 1); table[2 * t + 1] = UInt16(sy + 1)
        }
        let st = n <= stageTiles[0] ? 0 : 1                   // the small staging texture when the new tiles fit in one row
        let (stageA, stageB) = stages[st]
        let enc = cb.makeRenderCommandEncoder(descriptor: b.pass(stageA, stageB))!
        enc.setRenderPipelineState(fillPipeline)
        enc.setVertexBuffer(tileBuffer, offset: 0, index: 0)
        enc.setVertexBuffer(stageConst[st], offset: 0, index: 1)
        enc.setFragmentTexture(lat0, index: 1); enc.setFragmentTexture(rest, index: 2)
        enc.setFragmentBuffer(weights, offset: 0, index: 0); enc.setFragmentBuffer(weights, offset: 0, index: 1)
        enc.setFragmentBuffer(grids, offset: 0, index: 2)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: n)
        enc.endEncoding()
        let blit = cb.makeBlitCommandEncoder()!
        for (j, (t, slot)) in list.enumerated() {
            let side = min(tile, size >> levelOf[t]) + 2
            let from = MTLOrigin(x: (j % slots) * (tile + 2), y: (j / slots) * (tile + 2), z: 0)
            let to = MTLOrigin(x: (slot % slots) * (tile + 2), y: (slot / slots) * (tile + 2), z: 0)
            for (src, dst) in [(stageA, a), (stageB, bTex)] {
                blit.copy(from: src, sourceSlice: 0, sourceLevel: 0, sourceOrigin: from, sourceSize: MTLSize(width: side, height: side, depth: 1),
                          to: dst, destinationSlice: 0, destinationLevel: 0, destinationOrigin: to)
            }
        }
        blit.endEncoding()
    }

    /// The cache with every tile of every level present: what each frame of the loop is compared with.
    func buildComplete() throws {
        var table = [UInt16](repeating: 0, count: nTiles * 2)
        let list = allTiles.enumerated().map { ($1, $0) }
        var at = 0
        while at < list.count {
            let end = min(at + stageTiles[1], list.count)
            let cb = gpu.queue.makeCommandBuffer()!
            encodeFill(cb, Array(list[at..<end]), fullA, fullB, &table)
            _ = try finish(cb)
            at = end
        }
        upload(fullPage, table)
    }

    func encodePicture(_ cb: MTLCommandBuffer, _ a: MTLTexture, _ bTex: MTLTexture, _ pageTexture: MTLTexture, _ ca: MTLTexture, _ cbTex: MTLTexture, _ cam: MTLBuffer) {
        let enc = cb.makeRenderCommandEncoder(descriptor: b.pass(a, bTex))!
        enc.setRenderPipelineState(picturePipeline)
        for (i, t) in [b.look, pageTexture, ca, cbTex].enumerated() { enc.setFragmentTexture(t, index: i) }
        enc.setFragmentBuffer(pictureConst, offset: 0, index: 2)
        enc.setFragmentBuffer(cam, offset: 0, index: 3)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
    }

    /// An empty cache holding only the always-present small levels.
    func reset() throws {
        var s = LoopState()
        s.slotOf = [Int](repeating: -1, count: nTiles); s.lastSeen = [Int](repeating: -1000, count: nTiles)
        s.waiting = [Bool](repeating: false, count: nTiles)
        s.pageTable = [UInt16](repeating: 0, count: nTiles * 2)
        s.feedback = [UInt16](repeating: 0xFFFF, count: feedW * feedH * 2)
        s.owner = [Int](repeating: -1, count: b.capacity + fixedTiles.count)
        s.free = Array((fixedTiles.count..<(b.capacity + fixedTiles.count)).reversed())
        var list: [(Int, Int)] = []
        for (j, t) in fixedTiles.enumerated() { s.slotOf[t] = j; s.owner[j] = t; list.append((t, j)) }
        let cb = gpu.queue.makeCommandBuffer()!
        encodeFill(cb, list, cacheA, cacheB, &s.pageTable)
        _ = try finish(cb)
        upload(page, s.pageTable)
        state = s
    }

    /// One frame of the loop. f counts frames; cam is the camera. Returns GPU ms, CPU ms, tiles decoded, tiles still waiting, tiles evicted.
    /// With `load` set, the load pass runs just before the frame's command buffer; it is not in the GPU time, and the
    /// CPU time does not count it either (it falls between t1 and t2).
    func step(_ f: Int, _ cam: MTLBuffer, load: LoadPass? = nil) throws -> (Double, Double, Int, Int, Int) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        var s = state                                      // work on a local copy; it goes back when the frame ends
        state = LoopState()
        defer { state = s }
        let levelOf = self.levelOf, pageRow = self.pageRow, pageWidth = self.pageWidth, fixed = fixedTiles.count, budget = b.budget
        for v in s.feedback where v != 0xFFFF {            // 1. what the previous frame asked for
            let t = (pageRow[Int((v >> 10) & 7)] + Int((v >> 5) & 31)) * pageWidth + Int(v & 31)
            s.lastSeen[t] = f - 1
            if s.slotOf[t] < 0 && !s.waiting[t] { s.waiting[t] = true; s.pending.append(t) }
        }
        s.pending.sort { levelOf[$0] > levelOf[$1] }        // 2. coarser levels first, at most `budget` tiles
        var list: [(Int, Int)] = [], keep: [Int] = [], evicted = 0
        for t in s.pending {
            if s.lastSeen[t] < f - 8 { s.waiting[t] = false; continue }       // nobody has asked for it lately: forget it
            if list.count >= budget { keep.append(t); continue }
            var slot = s.free.popLast() ?? -1
            if slot < 0 {                                  // the cache is full: evict the tile seen longest ago, unless all are in use
                var victim = -1
                for o in fixed..<s.owner.count where s.lastSeen[s.owner[o]] < f - 1 && (victim < 0 || s.lastSeen[s.owner[o]] < s.lastSeen[s.owner[victim]]) { victim = o }
                if victim < 0 { keep.append(t); continue }
                let old = s.owner[victim]
                s.slotOf[old] = -1; s.pageTable[2 * old] = 0; s.pageTable[2 * old + 1] = 0
                slot = victim; evicted += 1
            }
            s.slotOf[t] = slot; s.owner[slot] = t; s.waiting[t] = false
            list.append((t, slot))
        }
        s.pending = keep
        let cb = gpu.queue.makeCommandBuffer()!
        encodeFill(cb, list.sorted { $0.0 < $1.0 }, cacheA, cacheB, &s.pageTable)   // also writes the new tiles into the page table
        if !list.isEmpty || evicted > 0 { upload(page, s.pageTable) }
        feedConst.contents().storeBytes(of: Int32((f * 37) % 64), toByteOffset: 76, as: Int32.self)   // this frame's jitter
        let t1 = DispatchTime.now().uptimeNanoseconds
        encodePicture(cb, b.outA, b.outB, page, cacheA, cacheB, cam)                                  // 3. the picture
        let rp = MTLRenderPassDescriptor()                                                             // 4. the feedback for the next frame
        rp.colorAttachments[0].texture = feed; rp.colorAttachments[0].loadAction = .dontCare; rp.colorAttachments[0].storeAction = .store
        let enc = cb.makeRenderCommandEncoder(descriptor: rp)!
        enc.setRenderPipelineState(feedPipeline)
        enc.setFragmentTexture(b.look, index: 0)
        enc.setFragmentBuffer(feedConst, offset: 0, index: 2)
        enc.setFragmentBuffer(cam, offset: 0, index: 3)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        let gpuMs = try finish(cb, after: load)
        let t2 = DispatchTime.now().uptimeNanoseconds
        feed.getBytes(&s.feedback, bytesPerRow: feedW * 4, from: MTLRegionMake2D(0, 0, feedW, feedH), mipmapLevel: 0)
        let t3 = DispatchTime.now().uptimeNanoseconds
        return (gpuMs, Double(t1 - t0 + t3 - t2) / 1e6, list.count, s.pending.count, evicted)
    }

    func run(_ move: (name: String, speed: Double, turn: Double), repeats: Int, dump: URL?) throws -> Record {
        let cams = b.cameraBuffers(move), frames = cams.count, total = frames + hold
        func cam(_ f: Int) -> MTLBuffer { return cams[min(f, frames - 1)] }   // after the move the camera holds still for `hold` frames
        let before = thermalName()
        // Timing: `repeats` runs from an empty cache, nothing read back but the small feedback image.
        // Both states (see Support.swift). Alone: a pause, then 300 frames of the sampling pass before each repeat.
        // Loaded: the load pass before every frame of the loop, and before 30 frames of the sampling pass first.
        // The load pass draws to its own target, so the loop decodes and evicts the same tiles in both states.
        func timing(_ load: LoadPass?) throws -> (gpu: [[Double]], cpu: [[Double]], decoded: [Int], backlog: [Int], evictions: [Int]) {
            var gpuMs = [[Double]](repeating: [], count: total), cpuMs = gpuMs
            var decoded = [Int](repeating: 0, count: total), backlog = decoded, evictions = decoded
            if load == nil { idlePause() }
            for _ in 0..<repeats {
                try reset()
                for _ in 0..<(load == nil ? warmUpAlone : warmUpLoaded) {
                    let cb = gpu.queue.makeCommandBuffer()!
                    encodePicture(cb, b.outA, b.outB, page, cacheA, cacheB, cams[0])
                    _ = try finish(cb, after: load)
                }
                for f in 0..<total {
                    let (g, c, n, w, e) = try step(f, cam(f), load: load)
                    gpuMs[f].append(g); cpuMs[f].append(c); decoded[f] = n; backlog[f] = w; evictions[f] = e
                }
            }
            return (gpuMs, cpuMs, decoded, backlog, evictions)
        }
        let load = try gpu.load()
        let (gpuMs, cpuMs, decoded, backlog, evictions) = try timing(nil)
        let loadedRun = try timing(load)
        let after = thermalName()
        // Quality: the same run once more (the loop is deterministic), each frame compared with the image that has every tile.
        var psnr = [Double](repeating: 0, count: total), differs = psnr
        var last: [UInt8] = []
        try reset()
        for f in 0..<total {
            _ = try step(f, cam(f))
            let cb = gpu.queue.makeCommandBuffer()!
            encodePicture(cb, compA, compB, fullPage, fullA, fullB, cam(f))
            _ = try finish(cb)
            let shownImage = gpu.readPair(b.outA, b.outB), complete = gpu.readPair(compA, compB)
            var sum = 0.0, bad = 0
            shownImage.withUnsafeBufferPointer { x in
                complete.withUnsafeBufferPointer { y in
                    for i in 0..<(width * height) {
                        var worst = 0, s = 0
                        for k in 0..<8 {
                            let d = abs(Int(x[8 * i + k]) - Int(y[8 * i + k]))
                            s += d * d
                            if d > worst { worst = d }
                        }
                        sum += Double(s)
                        if worst > 1 { bad += 1 }
                    }
                }
            }
            psnr[f] = sum == 0 ? 99.0 : 10.0 * log10(255.0 * 255.0 * Double(b.shown) * 8.0 / sum)   // over the pixels that show the material
            differs[f] = Double(bad) / Double(b.shown)
            if f == total - 1 { last = shownImage }
        }
        if let dump = dump {
            try FileManager.default.createDirectory(at: dump, withIntermediateDirectories: true)
            try Data(last).write(to: dump.appendingPathComponent("shader_\(which)_\(move.name)_last.u8"))
        }

        let g = gpuMs.map(median), c = cpuMs.map(median)
        let gl = loadedRun.gpu.map(median), cl = loadedRun.cpu.map(median)
        let fastest = gpuMs.map { $0.min()! }, fastestLoaded = loadedRun.gpu.map { $0.min()! }
        let moving = (fps / 2 + 1)...fps                       // the second half of the move: the cold start is over
        func part(_ v: [Double], _ r: ClosedRange<Int>) -> [Double] { return Array(v[r]) }
        let done = (0..<total).first { differs[$0] <= 0.001 }
        var rec: Record = ["method": "ours", "codec": "A-mip", "name": "phone_cache_\(label)_\(move.name)_b\(b.budget)",
                           "material": b.meta["material"] as! String, "materials_in_view": 1, "resolution": size,
                           "device": "Metal, " + gpu.device.name, "folder": b.meta["source_folder"] as! String, "move": move.name, "repeats": repeats,
                           "mip": "full chain, texel cache loop: feedback at 1/8 resolution, one frame of delay, budget, LRU eviction, fallback; \(width)x\(height); lookups computed on the device",
                           "budget_tiles_per_frame": b.budget, "capacity_tiles": b.capacity, "capacity_bytes": b.capacity * (tile + 2) * (tile + 2) * 8,
                           "cache_texture_bytes": cacheA.width * cacheA.height * 8,
                           "frames_of_move": frames, "frames_of_hold": hold, "gpu_ms": g, "cpu_ms": c, "decoded": decoded, "backlog": backlog,
                           "evicted": evictions, "psnr_vs_complete": psnr, "share_differs": differs,
                           "cold_start_complete_at_frame": done ?? -1, "first_frame_psnr_vs_complete": psnr[0],
                           "cold_start_gpu_ms_mean": mean(part(g, 1...(fps / 2))), "moving_gpu_ms_mean": mean(part(g, moving)),
                           "moving_gpu_ms_max": part(g, moving).max()!, "all_frames_gpu_ms_max": g.max()!,
                           "moving_cpu_ms_mean": mean(part(c, moving)), "moving_cpu_ms_max": part(c, moving).max()!,
                           "moving_share_differs_max": part(differs, moving).max()!, "moving_psnr_median": medianOfSorted(part(psnr, moving)),
                           "moving_decoded_mean": mean(decoded[moving].map(Double.init)), "evicted_total": evictions.reduce(0, +),
                           "hold_gpu_ms": mean(Array(g.suffix(10))), "hold_share_differs_last": differs[total - 1], "hold_psnr_last": psnr[total - 1],
                           "thermal_before": before, "thermal_after": after]
        // The same definitions in the loaded state, and the fastest repeat of each frame in both states.
        let loadedFields: Record = [
            "repeats_loaded": repeats, "gpu_ms_loaded": gl, "cpu_ms_loaded": cl,
            "gpu_ms_fastest": fastest, "gpu_ms_fastest_loaded": fastestLoaded,
            "moving_gpu_ms_min": part(g, moving).min()!, "hold_gpu_ms_min": g.suffix(10).min()!, "hold_gpu_ms_max": g.suffix(10).max()!,
            "cold_start_gpu_ms_mean_loaded": mean(part(gl, 1...(fps / 2))), "moving_gpu_ms_mean_loaded": mean(part(gl, moving)),
            "moving_gpu_ms_min_loaded": part(gl, moving).min()!, "moving_gpu_ms_max_loaded": part(gl, moving).max()!,
            "all_frames_gpu_ms_max_loaded": gl.max()!, "moving_cpu_ms_mean_loaded": mean(part(cl, moving)),
            "hold_gpu_ms_loaded": mean(Array(gl.suffix(10))), "hold_gpu_ms_min_loaded": gl.suffix(10).min()!, "hold_gpu_ms_max_loaded": gl.suffix(10).max()!,
            "loaded_same_tiles_as_alone": loadedRun.decoded == decoded && loadedRun.backlog == backlog && loadedRun.evictions == evictions,
            "warm_up_frames": warmUpAlone, "warm_up_frames_loaded": warmUpLoaded,
            "load_pass": load.info, "idle_pause_s": idlePauseSeconds, "states": statesNote]
        rec.merge(loadedFields) { $1 }
        // The last frame against the view computed in Python (scripts/phone_export.py), on the rows the app carries.
        let reference = b.folder.appendingPathComponent("py_last_\(move.name)_\(which).u8")
        if let py = try? Data(contentsOf: reference) {
            var within1 = 0, largest = 0, checked = 0
            py.withUnsafeBytes { (ref: UnsafeRawBufferPointer) in
                var r = 0
                for y in stride(from: 0, to: height, by: b.rowsStep) {
                    for x in 0..<width where b.baseLook[4 * (y * width + x) + 3] > 0.5 {
                        for k in 0..<8 {
                            let d = abs(Int(last[(y * width + x) * 8 + k]) - Int(ref[r + x * 8 + k]))
                            if d <= 1 { within1 += 1 }
                            if d > largest { largest = d }
                            checked += 1
                        }
                    }
                    r += width * 8
                }
            }
            rec["last_frame_share_within_1_of_python"] = Double(within1) / Double(max(checked, 1))
            rec["last_frame_max_diff_to_python"] = largest
            rec["last_frame_values_checked"] = checked
            rec["reference_rows"] = "every \(b.rowsStep)th row"
        }
        rec.merge(environment(gpu.device)) { $1 }
        return rec
    }
}
