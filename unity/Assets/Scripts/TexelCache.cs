using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;

// The texel cache: codec A at run time with no decoded texture on the GPU.
// The GPU holds the latents, the weights and one cache texture of fixed size. Every frame:
//   feedback   the wall is drawn at 1/8 resolution with CacheFeedback.shader; each pixel says which tiles it wants
//   delay      that small picture is read back; the tiles it names are decoded in a later frame
//   budget     at most Budget tiles are decoded per frame, coarser levels first (TexelCache.compute)
//   fixed size Capacity slots; when all are taken, the tile that was seen longest ago gives up its slot
//   fallback   a pixel whose tile is missing samples the next coarser level that is there (Wall.shader)
// Levels 5 and up (7 small tiles) are decoded once at the start and never leave.
// The same loop as shader/cache_demo.swift and phone/GreybrickBench.swiftpm/Core/CacheBench.swift.
public class TexelCache
{
    public const int Tile = 64;            // texels per side of a tile
    public const int Stored = Tile + 2;    // a tile is stored with a 1-texel border
    public const int SlotsPerRow = 38;     // slots per row of the cache texture
    public const int Capacity = 628;       // slots for tiles that come and go
    public const int Budget = 32;          // tiles decoded per frame, at most
    public const int Always = 5;           // levels from this one up are always in the cache
    public const int FeedbackScale = 8;    // screen pixels per feedback pixel

    public RenderTexture cacheA, cacheB;   // the cache texture: 8 channels in two RGBA8 textures
    public ComputeBuffer cells, weights;   // the latents and the MLP weights, as the per-pixel mode holds them
    public ComputeBuffer pageBuffer;       // one uint per tile: where it is in the cache, or 0

    // What the last Step did, for the labels and the checks.
    public int decodedLast, evictedLast, waitingLast, feedbackImagesLast;
    public int wantedLast;                 // tiles the latest feedback picture named (the 7 always-present ones not counted)
    public long decodedTotal, evictedTotal;
    public int Used { get { return fixedTiles + Capacity - free.Count; } }

    readonly CodecFile file;
    readonly ComputeShader shader;
    readonly int kernel;
    readonly Material feedbackMaterial;
    readonly CommandBuffer commands = new CommandBuffer { name = "texel cache feedback" };
    readonly ComputeBuffer tileBuffer;
    readonly int[] tileData = new int[5 * 64];
    RenderTexture feedback;

    // The tiles of the whole mip chain, numbered row by row of the page table.
    readonly int pageWidth, pageRows, tileCount, fixedTiles;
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

    public TexelCache(CodecFile file, ComputeShader shader, Shader feedbackShader)
    {
        this.file = file;
        this.shader = shader;
        kernel = shader.FindKernel("DecodeTiles");
        feedbackMaterial = new Material(feedbackShader);
        CodecDecoder.Upload(file, out cells, out weights);

        // Tiles per side of each level, and where each level starts in the page table.
        pageRow = new int[file.levels];
        pageWidth = file.size / Tile;
        for (int k = 0; k < file.levels; k++)
        {
            pageRow[k] = pageRows;
            pageRows += TilesPerSide(k);
        }
        tileCount = pageWidth * pageRows;
        levelOf = new int[tileCount];
        txOf = new int[tileCount];
        tyOf = new int[tileCount];
        var always = new List<int>();
        for (int i = 0; i < tileCount; i++) levelOf[i] = -1;          // entries to the right of a small level are unused
        for (int k = 0; k < file.levels; k++)
            for (int ty = 0; ty < TilesPerSide(k); ty++)
                for (int tx = 0; tx < TilesPerSide(k); tx++)
                {
                    int t = (pageRow[k] + ty) * pageWidth + tx;
                    levelOf[t] = k; txOf[t] = tx; tyOf[t] = ty;
                    if (k >= Always) always.Add(t);
                }
        fixedTiles = always.Count;

        int slots = Capacity + fixedTiles;
        int rows = (slots + SlotsPerRow - 1) / SlotsPerRow;
        cacheA = NewCacheTexture(SlotsPerRow * Stored, rows * Stored);
        cacheB = NewCacheTexture(SlotsPerRow * Stored, rows * Stored);
        pageTable = new uint[tileCount];
        pageBuffer = new ComputeBuffer(tileCount, 4);
        tileBuffer = new ComputeBuffer(tileData.Length, 4);
        slotOf = new int[tileCount];
        lastSeen = new int[tileCount];
        waiting = new bool[tileCount];
        owner = new int[slots];

        shader.SetBuffer(kernel, "Cells", cells);
        shader.SetBuffer(kernel, "Weights", weights);
        shader.SetBuffer(kernel, "Tiles", tileBuffer);
        shader.SetTexture(kernel, "CacheA", cacheA);
        shader.SetTexture(kernel, "CacheB", cacheB);
        Reset(always);
    }

    int TilesPerSide(int level) { return Mathf.Max(1, (file.size >> level) / Tile); }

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
    public long LatentBytes { get { return (file.cells.Length + file.weights.Length) * 4L; } }
    public long CacheBytes { get { return 2L * cacheA.width * cacheA.height * 4; } }
    public long PageBytes { get { return tileCount * 4L; } }
    public long FeedbackBytes(int screenWidth, int screenHeight)
    {
        return (long)(screenWidth / FeedbackScale) * (screenHeight / FeedbackScale) * 4;
    }
    public long GpuBytes(int screenWidth, int screenHeight)
    {
        return LatentBytes + CacheBytes + PageBytes + FeedbackBytes(screenWidth, screenHeight);
    }

    // An empty cache that holds only the always-present small levels.
    public void Reset() { Reset(null); }

    void Reset(List<int> always)
    {
        if (always == null)
        {
            always = new List<int>();
            for (int t = 0; t < tileCount; t++) if (levelOf[t] >= Always) always.Add(t);
        }
        foreach (AsyncGPUReadbackRequest r in requests) r.WaitForCompletion();
        requests.Clear();
        for (int t = 0; t < tileCount; t++) { pageTable[t] = 0; slotOf[t] = -1; lastSeen[t] = -1000; waiting[t] = false; }
        for (int s = 0; s < owner.Length; s++) owner[s] = -1;
        pending.Clear();
        free.Clear();
        for (int s = owner.Length - 1; s >= fixedTiles; s--) free.Push(s);
        seen = 0;
        drawn = 0;
        decodedTotal = evictedTotal = 0;
        var list = new List<int>();
        for (int j = 0; j < always.Count; j++) { Place(always[j], j); list.Add(always[j]); }
        Decode(list);
        pageBuffer.SetData(pageTable);
    }

    // Gives tile t the slot and writes its place into the page table.
    void Place(int t, int slot)
    {
        slotOf[t] = slot;
        owner[slot] = t;
        uint x = (uint)((slot % SlotsPerRow) * Stored + 1);       // + 1: past the border
        uint y = (uint)((slot / SlotsPerRow) * Stored + 1);
        pageTable[t] = x | (y << 16);
    }

    // Decodes the listed tiles into their slots: one dispatch, one slice of thread groups per tile.
    void Decode(List<int> tiles)
    {
        if (tiles.Count == 0) return;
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
        shader.SetInt("TextureSize", file.size);
        shader.SetInt("Bits", file.bits);
        shader.SetInt("LowBits", file.lowBits);
        shader.SetInt("CacheTile", Tile);
        int groups = (Stored + 7) / 8;                             // thread groups of 8x8 texels
        shader.Dispatch(kernel, groups, groups, tiles.Count);
    }

    // Gives the wall material what the picture pass reads.
    public void Bind(Material material)
    {
        material.SetBuffer("PageTable", pageBuffer);
        material.SetTexture("_CacheA", cacheA);
        material.SetTexture("_CacheB", cacheB);
        material.SetVector("CacheTexel", new Vector4(1f / cacheA.width, 1f / cacheA.height, 0f, 0f));
        SetShape(material);
    }

    void SetShape(Material material)
    {
        material.SetInt("CacheTextureSize", file.size);
        material.SetInt("CacheLevels", file.levels);
        material.SetInt("CacheTile", Tile);
        material.SetInt("CachePageWidth", pageWidth);
        material.SetInt("CacheAlways", Always);
    }

    // One frame of the loop, before the picture is drawn.
    // wait = true: the feedback picture of the last Step is waited for, so it takes effect exactly one frame
    // later (the checks use this; the result is then the same on every run).
    // wait = false: feedback pictures are used when the GPU hands them over, usually a few frames later.
    public void Step(Camera camera, Mesh mesh, Matrix4x4 localToWorld, float uvScale, bool wait)
    {
        // 1. What earlier frames asked for.
        feedbackImagesLast = 0;
        while (requests.Count > 0)
        {
            AsyncGPUReadbackRequest request = requests.Peek();
            if (wait) request.WaitForCompletion();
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
                int t = (pageRow[(code >> 10) & 7] + ((code >> 5) & 31)) * pageWidth + (code & 31);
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
        foreach (int t in pending)
        {
            if (lastSeen[t] < seen - 7) { waiting[t] = false; continue; }
            if (list.Count >= Budget) { keep.Add(t); continue; }
            int slot = free.Count > 0 ? free.Pop() : -1;
            if (slot < 0)
            {
                // The cache is full: take the slot of the tile seen longest ago, but never one that the
                // latest feedback picture named.
                int victim = -1;
                for (int s = fixedTiles; s < owner.Length; s++)
                    if (lastSeen[owner[s]] < seen && (victim < 0 || lastSeen[owner[s]] < lastSeen[owner[victim]])) victim = s;
                if (victim < 0) { keep.Add(t); continue; }      // every tile is in use: this one waits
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
        Decode(list);
        if (list.Count > 0 || evictedLast > 0) pageBuffer.SetData(pageTable);
        decodedLast = list.Count;
        waitingLast = pending.Count;
        decodedTotal += decodedLast;
        evictedTotal += evictedLast;

        // 3. The feedback picture of this frame, for a later frame.
        DrawFeedback(camera, mesh, localToWorld, uvScale);
    }

    void DrawFeedback(Camera camera, Mesh mesh, Matrix4x4 localToWorld, float uvScale)
    {
        int width = Mathf.Max(1, camera.pixelWidth / FeedbackScale), height = Mathf.Max(1, camera.pixelHeight / FeedbackScale);
        if (feedback == null || feedback.width != width || feedback.height != height)
        {
            if (feedback != null) feedback.Release();
            feedback = new RenderTexture(width, height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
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
        feedbackMaterial.SetFloat("_UvScale", uvScale);
        feedbackMaterial.SetFloat("FeedbackScale", FeedbackScale);
        feedbackMaterial.SetInt("FeedbackParity", drawn & 1);
        commands.Clear();
        commands.SetRenderTarget(feedback);
        commands.ClearRenderTarget(false, true, Color.white);       // white = 0xFFFF twice = nothing wanted
        commands.SetViewProjectionMatrices(camera.worldToCameraMatrix, projection);
        commands.DrawMesh(mesh, localToWorld, feedbackMaterial, 0, 0);
        Graphics.ExecuteCommandBuffer(commands);
        requests.Enqueue(AsyncGPUReadback.Request(feedback, 0, TextureFormat.RGBA32));
        drawn++;
    }

    public void Release()
    {
        foreach (AsyncGPUReadbackRequest r in requests) r.WaitForCompletion();
        requests.Clear();
        cells.Release();
        weights.Release();
        pageBuffer.Release();
        tileBuffer.Release();
        commands.Release();
        cacheA.Release();
        cacheB.Release();
        if (feedback != null) feedback.Release();
    }
}
