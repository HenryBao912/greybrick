// The texel cache: what the picture pass (Wall.shader) and the feedback pass (CacheFeedback.shader) share.
// The mip chain is cut into tiles of CacheTile x CacheTile texels per level. A level smaller than a tile is one tile.
// The page table has one entry per tile: where the tile sits in the cache texture, or 0 if it is not there.
#ifndef TEXEL_CACHE_COMMON_INCLUDED
#define TEXEL_CACHE_COMMON_INCLUDED

int CacheTextureSize;    // level-0 texels per side (2048)
int CacheLevels;         // mip levels (12)
int CacheTile;           // texels per side of a tile (64)
int CachePageWidth;      // tiles per side of level 0 = entries per row of the page table (32)
int CacheAlways;         // levels from this one up are always in the cache (5)

// Tiles per side of mip level k.
int TilesPerSide(int k)
{
    return max(1, (CacheTextureSize >> k) / CacheTile);
}

// Row of the page table where level k starts: the levels lie one under another.
int PageRowOf(int k)
{
    int row = 0;
    for (int i = 0; i < k; i++) row += TilesPerSide(i);
    return row;
}

// The mip level a GPU would choose for an isotropic lookup: log2 of the texels one pixel step covers,
// the larger of the two screen directions. p is the position in level-0 texels.
float MipLevel(float2 dx, float2 dy)
{
    return 0.5 * log2(max(dot(dx, dx), dot(dy, dy)));
}

// Position inside mip level k, in texels of that level, from the position in level-0 texels. The texture repeats.
float2 TexelOfLevel(float2 p, int k)
{
    float size = float(CacheTextureSize >> k);
    float2 t = p / float(1 << k);
    return t - floor(t / size) * size;
}

// The tile that holds texel position t of level k.
int2 TileOf(float2 t, int k)
{
    int size = CacheTextureSize >> k;
    int tile = min(CacheTile, size);
    return min(int2(t) / tile, int2(size / tile - 1, size / tile - 1));
}

#endif
