using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

// The texel cache: codec A at run time with no decoded texture on the GPU.
// The GPU holds the latents and the weights of every material and ONE cache texture of fixed size, which all
// materials share. Every frame:
//   feedback   the surfaces are drawn at 1/8 resolution with CacheFeedback.shader; each pixel says which tiles it wants
//   delay      that small picture is read back; the tiles it names are decoded in a later frame
//   budget     at most Budget tiles are decoded per frame, coarser levels first (TexelCache.compute)
//   fixed size `capacity` slots; when all are taken, the tile that was seen longest ago gives up its slot
//   fallback   a pixel whose tile is missing samples the next coarser level that is there (Wall.shader)
// Levels 5 and up of every material (7 small tiles each) are decoded once at the start and never leave.
// The cache texture is either two RGBA8 textures (8 bytes per texel) or, with `compressed`, one ASTC 4x4 texture
// (3 bytes per texel: three maps of 8 bits per texel). For the compressed one the compute shader also encodes
// the blocks (AstcEncode.hlsl) into an integer texture, and each tile is copied from there into its slot.
// The same loop as shader/cache_demo.swift and phone/GreybrickBench.swiftpm/Core/CacheBench.swift.
public class TexelCache
{
    public const int Tile = 64;            // texels per side of a tile
    public const int Stored = Tile + 2;    // a tile is stored with a 1-texel border
    public const int SlotsPerRow = 38;     // slots per row of the cache texture
    public const int Capacity = 628;       // slots for tiles that come and go, unless another number is given
    public const int Budget = 32;          // tiles decoded per frame, at most, over all materials
    public const int Always = 5;           // levels from this one up are always in the cache
    public const int FeedbackScale = 8;    // screen pixels per feedback pixel
    public const int MaxMaterials = 8;     // the feedback picture has 3 bits for the material
    // The compressed cache: a tile has a border of 2 texels, so that it is a whole number of 4x4 blocks.
    public const int AstcStored = Tile + 4;            // 68 texels = 17 blocks
    public const int AstcBlocks = AstcStored / 4;
    public const int AstcMaps = 3;                     // colour, normal, AO with roughness, side by side in a slot
    public const int AstcSlotWidth = AstcMaps * AstcStored;
    public const int AstcSlotsPerRow = 12;

    // One surface that shows one of the materials: what the feedback pass draws.
    public struct Surface
    {
        public Mesh mesh;
        public Matrix4x4 localToWorld;
        public float uvScale;
        public int material;
    }

    public readonly int capacity;          // slots for tiles that come and go
    public readonly int materials;         // materials that share the cache
    public readonly bool compressed;       // the cache texture is ASTC 4x4
    public RenderTexture cacheA, cacheB;   // the cache texture: 8 channels in two RGBA8 textures (not compressed)
    public Texture2D cacheAstc;            // the cache texture: one ASTC 4x4 texture (compressed)
    RenderTexture blocks;                  // compressed: the blocks of this frame's tiles, one 128-bit texel per block
    RenderTexture scratchA, scratchB;      // compressed: the texels of this frame's tiles before they are encoded
    public ComputeBuffer[] cells, weights; // per material: the latents and the MLP weights, as the per-pixel mode holds them
    public ComputeBuffer pageBuffer;       // one uint per tile of every material: where it is in the cache, or 0

    // What the last Step did, for the labels and the checks.
    public int decodedLast, evictedLast, waitingLast, feedbackImagesLast;
    public int wantedLast;                 // tiles the latest feedback picture named (the always-present ones not counted)
    public long decodedTotal, evictedTotal;
    public double stepCpuMs;               // CPU time of the last Step: readback, tile manager, queueing the decode and the feedback draw
    // Set by a loop that draws many frames inside one frame of the player (the phone's back-to-back timing):
    // Unity then does not look at the readback requests by itself, so Step asks each one.
    public bool pollReadback;
    // A tile that gets a slot in a step can lose it again in the same step, when the cache is full and a later
    // tile of the step takes the slot of the tile seen longest ago. Such a tile is still decoded, to nowhere (and
    // the compressed cache then logs an error for its copy). With this set, it is left out of the decode.
    // The pictures are the same either way. Set by the phone's timing; not set in the Mac runs logged so far.
    public bool skipLostTiles;
    public int Used { get { return fixedTiles + capacity - free.Count; } }
    public int Slots { get { return fixedTiles + capacity; } }

    readonly CodecFile[] files;
    readonly ComputeShader shader;
    readonly int kernel, scratchKernel, encodeKernel;
    readonly Material feedbackMaterial;
    readonly CommandBuffer commands = new CommandBuffer { name = "texel cache feedback" };
    readonly MaterialPropertyBlock block = new MaterialPropertyBlock();
    readonly ComputeBuffer tileBuffer;
    readonly int[] tileData;
    readonly Surface[] one = new Surface[1];
    readonly System.Diagnostics.Stopwatch clock = new System.Diagnostics.Stopwatch();
    RenderTexture feedback;

    // The tiles of one material's mip chain, numbered row by row of its page table. Tile t of material m has
    // the number m * tileCount + t in every array below.
    readonly int size, levels, pageWidth, pageRows, tileCount, fixedTiles;
    readonly int[] pageRow, levelOf, txOf, tyOf;

    // The state of the loop.
    readonly uint[] pageTable;
    readonly int[] slotOf;                 // tile -> slot, or -1
    readonly int[] lastSeen;               // tile -> number of the last feedback picture that named it
    readonly bool[] waiting;               // tile is in `pending`
    readonly int[] owner;                  // slot -> tile, or -1
    readonly Stack<int> free = new Stack<int>();
    List<int> pending = new List<int>();
    readonly Queue<AsyncGPUReadbackRequest> requests = new Queue<AsyncGPUReadbackRequest>();
    int seen;                              // feedback pictures processed so far
    int drawn;                             // feedback pictures drawn so far

    // One material and the usual capacity: mode 6 of the demo.
    public TexelCache(CodecFile file, ComputeShader shader, Shader feedbackShader)
        : this(new[] { file }, shader, feedbackShader, Capacity) { }

    // Several materials of the same size that share one cache of `capacity` tiles.
    public TexelCache(CodecFile[] files, ComputeShader shader, Shader feedbackShader, int capacity, bool compressed = false)
    {
        this.compressed = compressed;
        if (files.Length < 1 || files.Length > MaxMaterials) throw new System.ArgumentException("1 to 8 materials");
        foreach (CodecFile f in files)
            if (f.size != files[0].size || f.levels != files[0].levels) throw new System.ArgumentException("the materials must have one size");
        this.files = files;
        this.shader = shader;
        this.capacity = capacity;
        materials = files.Length;
        size = files[0].size;
        levels = files[0].levels;
        kernel = shader.FindKernel("DecodeTiles");
        scratchKernel = shader.FindKernel("DecodeScratch");
        encodeKernel = shader.FindKernel("EncodeTiles");
        feedbackMaterial = new Material(feedbackShader);
        cells = new ComputeBuffer[materials];
        weights = new ComputeBuffer[materials];
        for (int m = 0; m < materials; m++) CodecDecoder.Upload(files[m], out cells[m], out weights[m]);

        // Tiles per side of each level, and where each level starts in a material's page table.
        pageRow = new int[levels];
        pageWidth = size / Tile;
        for (int k = 0; k < levels; k++)
        {
            pageRow[k] = pageRows;
            pageRows += TilesPerSide(k);
        }
        tileCount = pageWidth * pageRows;
        int all = materials * tileCount;
        levelOf = new int[all];
        txOf = new int[all];
        tyOf = new int[all];
        for (int i = 0; i < all; i++) levelOf[i] = -1;                // entries to the right of a small level are unused
        for (int m = 0; m < materials; m++)
            for (int k = 0; k < levels; k++)
                for (int ty = 0; ty < TilesPerSide(k); ty++)
                    for (int tx = 0; tx < TilesPerSide(k); tx++)
                    {
                        int t = m * tileCount + (pageRow[k] + ty) * pageWidth + tx;
                        levelOf[t] = k; txOf[t] = tx; tyOf[t] = ty;
                        if (k >= Always) fixedTiles++;
                    }

        int slots = capacity + fixedTiles;
        if (compressed)
        {
            int rows = (slots + AstcSlotsPerRow - 1) / AstcSlotsPerRow;
            // ASTC 4x4, the stored bytes unchanged (linear), no mip chain, no copy on the CPU.
            cacheAstc = new Texture2D(AstcSlotsPerRow * AstcSlotWidth, rows * AstcStored, TextureFormat.ASTC_4x4, false, true);
            cacheAstc.filterMode = FilterMode.Bilinear;
            cacheAstc.wrapMode = TextureWrapMode.Clamp;
            cacheAstc.anisoLevel = 0;
            cacheAstc.Apply(false, true);
            blocks = new RenderTexture(AstcMaps * AstcBlocks, Budget * AstcBlocks, 0, GraphicsFormat.R32G32B32A32_UInt);
            blocks.enableRandomWrite = true;
            blocks.filterMode = FilterMode.Point;
            blocks.Create();
            scratchA = NewCacheTexture(AstcStored, Budget * AstcStored);
            scratchB = NewCacheTexture(AstcStored, Budget * AstcStored);
        }
        else
        {
            int rows = (slots + SlotsPerRow - 1) / SlotsPerRow;
            cacheA = NewCacheTexture(SlotsPerRow * Stored, rows * Stored);
            cacheB = NewCacheTexture(SlotsPerRow * Stored, rows * Stored);
        }
        pageTable = new uint[all];
        pageBuffer = new ComputeBuffer(all, 4);
        tileData = new int[5 * Mathf.Max(Budget, fixedTiles)];
        tileBuffer = new ComputeBuffer(tileData.Length, 4);
        slotOf = new int[all];
        lastSeen = new int[all];
        waiting = new bool[all];
        owner = new int[slots];

        Reset();
    }

    int TilesPerSide(int level) { return Mathf.Max(1, (size >> level) / Tile); }

    // An RGBA8 texture that a compute shader may write to and the wall shader filters. No mip chain:
    // the two mip levels of a lookup are two separate reads.
    static RenderTexture NewCacheTexture(int width, int height)
    {
        var t = new RenderTexture(width, height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
        t.enableRandomWrite = true;
        t.useMipMap = false;
        t.filterMode = FilterMode.Bilinear;
        t.wrapMode = TextureWrapMode.Clamp;
        t.Create();
        return t;
    }

    // GPU memory this mode needs, computed from the formats.
    public long LatentBytes { get { long sum = 0; foreach (CodecFile f in files) sum += f.GpuBytes; return sum; } }
    // Compressed: 8 bits per texel, and what a frame's tiles pass through: the integer texture of the blocks
    // (16 bytes per block) and the two RGBA8 textures of their texels.
    public long CacheBytes
    {
        get
        {
            if (compressed) return (long)cacheAstc.width * cacheAstc.height + (long)blocks.width * blocks.height * 16
                                   + 2L * scratchA.width * scratchA.height * 4;
            return 2L * cacheA.width * cacheA.height * 4;
        }
    }
    public int CacheWidth { get { return compressed ? cacheAstc.width : cacheA.width; } }
    public int CacheHeight { get { return compressed ? cacheAstc.height : cacheA.height; } }
    public long PageBytes { get { return materials * tileCount * 4L; } }
    // The feedback picture: RGBA8 and a 16-bit depth buffer, at 1/8 of the screen.
    public long FeedbackBytes(int screenWidth, int screenHeight)
    {
        return (long)(screenWidth / FeedbackScale) * (screenHeight / FeedbackScale) * (4 + 2);
    }
    public long GpuBytes(int screenWidth, int screenHeight)
    {
        return LatentBytes + CacheBytes + PageBytes + FeedbackBytes(screenWidth, screenHeight);
    }

    // An empty cache that holds only the always-present small levels.
    public void Reset()
    {
        foreach (AsyncGPUReadbackRequest r in requests) r.WaitForCompletion();
        requests.Clear();
        for (int t = 0; t < pageTable.Length; t++) { pageTable[t] = 0; slotOf[t] = -1; lastSeen[t] = -1000; waiting[t] = false; }
        for (int s = 0; s < owner.Length; s++) owner[s] = -1;
        pending.Clear();
        free.Clear();
        for (int s = owner.Length - 1; s >= fixedTiles; s--) free.Push(s);
        seen = 0;
        drawn = 0;
        decodedTotal = evictedTotal = 0;
        decodedLast = evictedLast = waitingLast = wantedLast = feedbackImagesLast = 0;
        var list = new List<int>();
        for (int t = 0; t < pageTable.Length; t++)
            if (levelOf[t] >= Always) { Place(t, list.Count); list.Add(t); }
        Decode(list);
        pageBuffer.SetData(pageTable);
    }

    // For the encoder check: the number of a tile, the tiles put into free slots and decoded at once (at most
    // Budget of them, so that the block texture still holds them all afterwards, in rising order of their numbers),
    // a tile's slot as a rectangle of the cache texture (border included), and the block texture.
    public int TileNumber(int material, int level, int tx, int ty)
    {
        return material * tileCount + (pageRow[level] + ty) * pageWidth + tx;
    }

    public void DecodeNow(List<int> tiles)
    {
        if (tiles.Count > Budget) throw new System.ArgumentException("at most " + Budget + " tiles");
        foreach (int t in tiles) Place(t, free.Pop());
        Decode(tiles);
        pageBuffer.SetData(pageTable);
    }

    public RectInt SlotRect(int tile)
    {
        int slot = slotOf[tile];
        if (compressed) return new RectInt((slot % AstcSlotsPerRow) * AstcSlotWidth, (slot / AstcSlotsPerRow) * AstcStored, AstcSlotWidth, AstcStored);
        return new RectInt((slot % SlotsPerRow) * Stored, (slot / SlotsPerRow) * Stored, Stored, Stored);
    }

    public RenderTexture BlockTexture { get { return blocks; } }

    // Gives tile t the slot and writes its place into the page table.
    void Place(int t, int slot)
    {
        slotOf[t] = slot;
        owner[slot] = t;
        uint x, y;
        if (compressed)
        {
            x = (uint)((slot % AstcSlotsPerRow) * AstcSlotWidth + 2);    // + 2: past the border
            y = (uint)((slot / AstcSlotsPerRow) * AstcStored + 2);
        }
        else
        {
            x = (uint)((slot % SlotsPerRow) * Stored + 1);       // + 1: past the border
            y = (uint)((slot / SlotsPerRow) * Stored + 1);
        }
        pageTable[t] = x | (y << 16);
    }

    // Decodes the listed tiles into their slots: one dispatch per material that has tiles in the list, one slice
    // of thread groups per tile. The tiles of one material follow each other in the tile buffer.
    void Decode(List<int> tiles)
    {
        if (tiles.Count == 0) return;
        tiles.Sort((a, b) => a.CompareTo(b));                      // by material, then by tile
        if (compressed) { Encode(tiles); return; }
        shader.SetBuffer(kernel, "Tiles", tileBuffer);
        shader.SetTexture(kernel, "CacheA", cacheA);
        shader.SetTexture(kernel, "CacheB", cacheB);
        for (int j = 0; j < tiles.Count; j++)
        {
            int t = tiles[j], slot = slotOf[t];
            tileData[5 * j] = levelOf[t];
            tileData[5 * j + 1] = txOf[t];
            tileData[5 * j + 2] = tyOf[t];
            tileData[5 * j + 3] = (slot % SlotsPerRow) * Stored;
            tileData[5 * j + 4] = (slot / SlotsPerRow) * Stored;
        }
        tileBuffer.SetData(tileData, 0, 0, 5 * tiles.Count);
        shader.SetInt("CacheTile", Tile);
        int groups = (Stored + 7) / 8;                             // thread groups of 8x8 texels
        int first = 0;
        while (first < tiles.Count)
        {
            int m = tiles[first] / tileCount, last = first;
            while (last < tiles.Count && tiles[last] / tileCount == m) last++;
            shader.SetBuffer(kernel, "Cells", cells[m]);
            shader.SetBuffer(kernel, "Weights", weights[m]);
            shader.SetInt("TextureSize", files[m].size);
            shader.SetInt("Bits", files[m].bits);
            shader.SetInt("LowBits", files[m].lowBits);
            shader.SetInt("TileBase", first);
            shader.Dispatch(kernel, groups, groups, last - first);
            first = last;
        }
    }

    // The compressed cache: the listed tiles (sorted by material), at most Budget at a time. Their texels are
    // decoded into the scratch textures (one dispatch per material), encoded into the block texture (one dispatch
    // for all), and each tile's 51x17 blocks are copied into its slot of the ASTC texture. The copy is from an
    // integer texture with one texel per block to a compressed texture; the source region is counted in blocks
    // and the place in the destination in texels.
    void Encode(List<int> tiles)
    {
        shader.SetBuffer(scratchKernel, "Tiles", tileBuffer);
        shader.SetTexture(scratchKernel, "ScratchA", scratchA);
        shader.SetTexture(scratchKernel, "ScratchB", scratchB);
        shader.SetTexture(encodeKernel, "TexelsA", scratchA);
        shader.SetTexture(encodeKernel, "TexelsB", scratchB);
        shader.SetTexture(encodeKernel, "Blocks", blocks);
        shader.SetInt("CacheTile", Tile);
        int texelGroups = (AstcStored + 7) / 8, blockGroups = (AstcBlocks + 7) / 8;
        for (int start = 0; start < tiles.Count; start += Budget)
        {
            int count = Mathf.Min(Budget, tiles.Count - start);
            for (int j = 0; j < count; j++)
            {
                int t = tiles[start + j];
                tileData[5 * j] = levelOf[t];
                tileData[5 * j + 1] = txOf[t];
                tileData[5 * j + 2] = tyOf[t];
                tileData[5 * j + 3] = 0;
                tileData[5 * j + 4] = 0;
            }
            tileBuffer.SetData(tileData, 0, 0, 5 * count);
            int first = 0;
            while (first < count)
            {
                int m = tiles[start + first] / tileCount, last = first;
                while (last < count && tiles[start + last] / tileCount == m) last++;
                shader.SetBuffer(scratchKernel, "Cells", cells[m]);
                shader.SetBuffer(scratchKernel, "Weights", weights[m]);
                shader.SetInt("TextureSize", files[m].size);
                shader.SetInt("Bits", files[m].bits);
                shader.SetInt("LowBits", files[m].lowBits);
                shader.SetInt("TileBase", first);
                shader.Dispatch(scratchKernel, texelGroups, texelGroups, last - first);
                first = last;
            }
            shader.Dispatch(encodeKernel, blockGroups, blockGroups, count);
            for (int j = 0; j < count; j++)
            {
                int slot = slotOf[tiles[start + j]];
                Graphics.CopyTexture(blocks, 0, 0, 0, j * AstcBlocks, AstcMaps * AstcBlocks, AstcBlocks,
                                     cacheAstc, 0, 0, (slot % AstcSlotsPerRow) * AstcSlotWidth, (slot / AstcSlotsPerRow) * AstcStored);
            }
        }
    }

    // The shader keyword of this cache's picture pass.
    public string Keyword { get { return compressed ? "TEXEL_CACHE_ASTC" : "TEXEL_CACHE"; } }

    public void Bind(Material material, int materialIndex = 0)
    {
        material.SetBuffer("PageTable", pageBuffer);
        if (compressed) material.SetTexture("_CacheAstc", cacheAstc);
        else
        {
            material.SetTexture("_CacheA", cacheA);
            material.SetTexture("_CacheB", cacheB);
        }
        material.SetVector("CacheTexel", new Vector4(1f / CacheWidth, 1f / CacheHeight, 0f, 0f));
        material.SetInt("CachePageBase", materialIndex * tileCount);
        SetShape(material);
    }

    void SetShape(Material material)
    {
        material.SetInt("CacheTextureSize", size);
        material.SetInt("CacheLevels", levels);
        material.SetInt("CacheTile", Tile);
        material.SetInt("CachePageWidth", pageWidth);
        material.SetInt("CacheAlways", Always);
    }

    // One frame of the loop for one surface that shows material 0 (mode 6 of the demo).
    public void Step(Camera camera, Mesh mesh, Matrix4x4 localToWorld, float uvScale, bool wait)
    {
        one[0] = new Surface { mesh = mesh, localToWorld = localToWorld, uvScale = uvScale, material = 0 };
        Step(camera, one, wait);
    }

    // One frame of the loop, before the picture is drawn.
    // wait = true: the feedback picture of the last Step is waited for, so it takes effect exactly one frame
    // later (the checks use this; the result is then the same on every run).
    // wait = false: feedback pictures are used when the GPU hands them over, usually a few frames later.
    public void Step(Camera camera, IList<Surface> surfaces, bool wait)
    {
        clock.Restart();
        // 1. What earlier frames asked for.
        feedbackImagesLast = 0;
        while (requests.Count > 0)
        {
            AsyncGPUReadbackRequest request = requests.Peek();
            if (wait) request.WaitForCompletion();
            else if (pollReadback) request.Update();
            if (!request.done) break;
            requests.Dequeue();
            if (request.hasError) continue;
            seen++;
            feedbackImagesLast++;
            wantedLast = 0;
            NativeArray<byte> bytes = request.GetData<byte>();
            for (int i = 0; i + 1 < bytes.Length; i += 2)
            {
                int code = bytes[i] | (bytes[i + 1] << 8);
                if (code == 0xFFFF) continue;
                int m = code >> 13;
                if (m >= materials) continue;
                int t = m * tileCount + (pageRow[(code >> 10) & 7] + ((code >> 5) & 31)) * pageWidth + (code & 31);
                if (lastSeen[t] != seen) wantedLast++;
                lastSeen[t] = seen;
                if (slotOf[t] < 0 && !waiting[t]) { waiting[t] = true; pending.Add(t); }
            }
        }

        // 2. Coarser levels first, at most Budget tiles. A tile nobody has asked for lately is forgotten.
        pending.Sort((a, b) => levelOf[b] != levelOf[a] ? levelOf[b].CompareTo(levelOf[a]) : a.CompareTo(b));
        var list = new List<int>();
        var keep = new List<int>();
        evictedLast = 0;
        bool noVictim = false;                 // set when every tile in the cache is in use: the search need not be repeated
        foreach (int t in pending)
        {
            if (lastSeen[t] < seen - 7) { waiting[t] = false; continue; }
            if (list.Count >= Budget || (noVictim && free.Count == 0)) { keep.Add(t); continue; }
            int slot = free.Count > 0 ? free.Pop() : -1;
            if (slot < 0)
            {
                // The cache is full: take the slot of the tile seen longest ago, of any material, but never one
                // that the latest feedback picture named.
                int victim = -1;
                for (int s = fixedTiles; s < owner.Length; s++)
                    if (lastSeen[owner[s]] < seen && (victim < 0 || lastSeen[owner[s]] < lastSeen[owner[victim]])) victim = s;
                if (victim < 0) { noVictim = true; keep.Add(t); continue; }      // every tile is in use: this one waits
                int old = owner[victim];
                slotOf[old] = -1;
                pageTable[old] = 0;
                slot = victim;
                evictedLast++;
            }
            Place(t, slot);
            waiting[t] = false;
            list.Add(t);
        }
        pending = keep;
        if (skipLostTiles) list.RemoveAll(t => slotOf[t] < 0);
        Decode(list);
        if (list.Count > 0 || evictedLast > 0) pageBuffer.SetData(pageTable);
        decodedLast = list.Count;
        waitingLast = pending.Count;
        decodedTotal += decodedLast;
        evictedTotal += evictedLast;

        // 3. The feedback picture of this frame, for a later frame.
        DrawFeedback(camera, surfaces);
        stepCpuMs = clock.Elapsed.TotalMilliseconds;
    }

    void DrawFeedback(Camera camera, IList<Surface> surfaces)
    {
        int width = Mathf.Max(1, camera.pixelWidth / FeedbackScale), height = Mathf.Max(1, camera.pixelHeight / FeedbackScale);
        if (feedback == null || feedback.width != width || feedback.height != height)
        {
            if (feedback != null) feedback.Release();
            // A depth buffer, so that a surface behind another one asks for nothing.
            feedback = new RenderTexture(width, height, 16, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
            feedback.filterMode = FilterMode.Point;
            feedback.Create();
        }
        // Each feedback pixel stands for 8x8 screen pixels. A shift of the picture by a different whole
        // number of screen pixels in every frame makes each screen pixel the one that is asked, once in 64 frames.
        int jitter = (drawn * 37) % 64;
        float shiftX = (jitter & 7) + 0.5f - FeedbackScale / 2f, shiftY = (jitter >> 3) + 0.5f - FeedbackScale / 2f;
        Matrix4x4 projection = camera.projectionMatrix;
        projection.m02 += 2f * shiftX / camera.pixelWidth;
        projection.m12 += 2f * shiftY / camera.pixelHeight;

        SetShape(feedbackMaterial);
        feedbackMaterial.SetFloat("FeedbackScale", FeedbackScale);
        feedbackMaterial.SetInt("FeedbackParity", drawn & 1);
        commands.Clear();
        commands.SetRenderTarget(feedback);
        commands.ClearRenderTarget(true, true, Color.white);        // white = 0xFFFF twice = nothing wanted
        commands.SetViewProjectionMatrices(camera.worldToCameraMatrix, projection);
        for (int i = 0; i < surfaces.Count; i++)
        {
            block.SetFloat("_UvScale", surfaces[i].uvScale);
            block.SetFloat("CacheMaterial", surfaces[i].material);
            commands.DrawMesh(surfaces[i].mesh, surfaces[i].localToWorld, feedbackMaterial, 0, 0, block);
        }
        Graphics.ExecuteCommandBuffer(commands);
        requests.Enqueue(AsyncGPUReadback.Request(feedback, 0, TextureFormat.RGBA32));
        drawn++;
    }

    public void Release()
    {
        foreach (AsyncGPUReadbackRequest r in requests) r.WaitForCompletion();
        requests.Clear();
        for (int m = 0; m < materials; m++) { cells[m].Release(); weights[m].Release(); }
        pageBuffer.Release();
        tileBuffer.Release();
        commands.Release();
        if (compressed)
        {
            blocks.Release();
            Object.DestroyImmediate(blocks);
            scratchA.Release();
            scratchB.Release();
            Object.DestroyImmediate(scratchA);
            Object.DestroyImmediate(scratchB);
            Object.DestroyImmediate(cacheAstc);
        }
        else
        {
            cacheA.Release();
            cacheB.Release();
            Object.DestroyImmediate(cacheA);
            Object.DestroyImmediate(cacheB);
        }
        Object.DestroyImmediate(feedbackMaterial);
        if (feedback != null) { feedback.Release(); Object.DestroyImmediate(feedback); }
    }
}
