// Codec A v2 decoder: one texel of one mip level. Included by CodecDecode.hlsl when the keyword CODEC_V2 is on.
// The same steps as LayeredMipCodec.features and decode_feats in ntc/mip_layers.py, for the frozen v2 recipe:
//   1. layer 0 of the grids: the 4 neighbouring cells, 6 latents each, side by side (24 inputs)
//   2. layer 1 of the grids: the 4 neighbouring cells, 4 latents each, blended bilinearly (4 inputs)
//   3. 12 position values and the mip level as a one-hot input
//   4. a small MLP, 52 -> 64 -> 48 -> 32 -> 8. Mip levels 0 and 1 use one set of weights ("near"),
//      levels 2 and smaller use a second set of the same shape ("far").
// The multiply count per texel is the same as the first recipe's (7,424 without the one-hot inputs).
// It also reads a v3c file: v2 with finer grids in layer 0 for mip levels 4 and smaller ("fine_from": 2 in the
// header). The network is the same, so only the grid sizes and the cell size change (Layer0FineFrom).

// Network shape. CodecDecoder.cs refuses a file that does not match.
#define CODEC_IN 52      // 4 cells x 6 latents + 4 blended latents + 12 position values + 12 mip levels
#define CODEC_H1 64      // neurons in the three hidden layers
#define CODEC_H2 48
#define CODEC_H3 32
#define CODEC_OUT 8      // colour 3, normal 3, roughness 1, AO 1
#define CODEC_LEVELS 12  // mip levels of a 2048 texture
#define CODEC_FAR 2      // mip levels from this one up use the far decoder

// latents.bin exactly as it is in the file: one stream of bits, 32 per uint, the first bit of the file in the
// highest bit of the first uint. For each layer: its first grid, then its smaller grids. A cell is its latents one
// after another, latent 0 first. So the GPU holds the file's own size (rounded up to whole uints).
StructuredBuffer<uint> Cells;
// The near decoder, then the far decoder. Each: for every layer the weights (one row per neuron), then the biases.
StructuredBuffer<float> Weights;
int TextureSize;   // level-0 texels per side (2048)
int Layer1Start;   // the bit of Cells where layer 1 of the grids starts
int WeightsFar;    // index in Weights of the far decoder's first weight
int Layer0FineFrom;   // v3c: grids of layer 0 from this one on have twice the resolution (0: none, a v2 file)

// n bits (1 to 32) that start at bit `offset` of the stream, as a number.
uint ReadBits(int offset, int n)
{
    int word = offset >> 5, shift = offset & 31;
    uint value = Cells[word] << shift;
    if (shift + n > 32) value |= Cells[word + 1] >> (32 - shift);   // the part in the next uint; shift is not 0 here
    return value >> (32 - n);
}

// A layer's grid j serves mip levels 2j and 2j+1. Its side is TextureSize / 2^(2j + shift), at least 1.
// fine: grids from this one on have twice that side (0: none).
int LayerSide(int shift, int j, int fine)
{
    return max(1, TextureSize >> (2 * j + shift - ((fine > 0 && j >= fine) ? 1 : 0)));
}

// The 4 cells of one layer around texel t of mip level `level`, packed, in the order top-left, top-right,
// bottom-left, bottom-right. shift, ch, bits, low: the layer (cell size, latents per cell, bits per latent in the
// first grid and in the smaller grids). start: the bit of Cells where the layer starts.
// fine: grids from this one on have twice the resolution (0: none).
// latentBits: bits per latent in this grid. frac: where the texel centre lies between the 4 cells (for a blend).
void ReadLayer(int2 t, int level, int shift, int ch, int bits, int low, int start, int fine,
               out uint code[4], out int latentBits, out float2 frac)
{
    int j = level / 2;
    // A cell covers c x c texels of this level: 2^shift on the even level of the pair, half of that on the odd one,
    // and half again in a finer grid. That can be half a texel, so the code holds q = 2c, which is an integer.
    int q = (level % 2) == 1 ? (1 << shift) : (1 << (shift + 1));
    if (fine > 0 && j >= fine) q >>= 1;
    int side = LayerSide(shift, j, fine);
    // Top-left of the 4 cells around the texel centre: floor((t + 0.5) / c - 0.5), in integers.
    int nx = 4 * t.x + 2 - q, ny = 4 * t.y + 2 - q;        // never below 2 - q, so the floor is -1 when negative
    int x0 = nx < 0 ? -1 : nx / (2 * q);
    int y0 = ny < 0 ? -1 : ny / (2 * q);
    int xa = clamp(x0, 0, side - 1), xb = clamp(x0 + 1, 0, side - 1);
    int ya = clamp(y0, 0, side - 1), yb = clamp(y0 + 1, 0, side - 1);
    frac = float2(nx - x0 * 2 * q, ny - y0 * 2 * q) / float(2 * q);

    // Where grid j starts in the stream: the first grid at `bits` per latent, then the smaller grids at `low`.
    int first = start;
    latentBits = bits;
    if (j > 0)
    {
        int side0 = LayerSide(shift, 0, fine);
        int before = 0;                                     // cells of the smaller grids before grid j
        [loop] for (int i = 1; i < j; i++) before += LayerSide(shift, i, fine) * LayerSide(shift, i, fine);
        first = start + side0 * side0 * ch * bits + before * ch * low;
        latentBits = low;
    }
    int cellBits = ch * latentBits;
    code[0] = ReadBits(first + (ya * side + xa) * cellBits, cellBits);
    code[1] = ReadBits(first + (ya * side + xb) * cellBits, cellBits);
    code[2] = ReadBits(first + (yb * side + xa) * cellBits, cellBits);
    code[3] = ReadBits(first + (yb * side + xb) * cellBits, cellBits);
}

// Latent n of a packed cell of ch latents, as a value in [0, 1]. Latent 0 sits in the highest bits.
float Latent(uint code, int n, int ch, int latentBits)
{
    uint top = (1u << latentBits) - 1u;                     // largest code. Also the bit mask.
    return float((code >> (latentBits * (ch - 1 - n))) & top) / float(top);
}

// Triangle wave with period 1 and range [-1, 1]. Stands in for sin: no trigonometry in the shader.
float Triangle(float t)
{
    return 2.0 * abs(2.0 * (t - floor(t)) - 1.0) - 1.0;
}

// Hard GELU: x * clamp(x/3 + 0.5, 0, 1). A GELU-like activation with no exp.
float HardGelu(float x)
{
    return x * saturate(x / 3.0 + 0.5);
}

// t: texel inside mip level `level`. result: 8 channels, each already rounded to an 8-bit step.
void DecodeTexel(int2 t, int level, out float result[CODEC_OUT])
{
    float x[CODEC_IN];   // the MLP input
    uint code[4];
    int latentBits;
    float2 frac;
    int c, n;

    // 1. Layer 0: 6 latents per cell, 2 bits (4 in the smaller grids). The 4 cells go in side by side.
    ReadLayer(t, level, 1, 6, 2, 4, 0, Layer0FineFrom, code, latentBits, frac);
    [loop] for (c = 0; c < 4; c++)
        [loop] for (n = 0; n < 6; n++) x[6 * c + n] = Latent(code[c], n, 6, latentBits);

    // 2. Layer 1: 4 latents per cell, 4 bits (8 in the smaller grids), half the resolution of layer 0.
    // The 4 cells are blended, as a bilinear texture read would do.
    ReadLayer(t, level, 2, 4, 4, 8, Layer1Start, 0, code, latentBits, frac);
    [loop] for (n = 0; n < 4; n++)
    {
        float top = Latent(code[0], n, 4, latentBits) * (1.0 - frac.x) + Latent(code[1], n, 4, latentBits) * frac.x;
        float bottom = Latent(code[2], n, 4, latentBits) * (1.0 - frac.x) + Latent(code[3], n, 4, latentBits) * frac.x;
        x[24 + n] = top * (1.0 - frac.y) + bottom * frac.y;
    }

    // 3. Position: triangle waves over 8, 4 and 2 texels, in x and y, two phases each. Then the mip level, one-hot.
    float period = 8.0;
    [loop] for (int s = 0; s < 3; s++)
    {
        float tx = float(t.x) / period;
        float ty = float(t.y) / period;
        x[28 + 4 * s + 0] = Triangle(tx);
        x[28 + 4 * s + 1] = Triangle(tx + 0.25);
        x[28 + 4 * s + 2] = Triangle(ty);
        x[28 + 4 * s + 3] = Triangle(ty + 0.25);
        period *= 0.5;
    }
    [loop] for (int k = 0; k < CODEC_LEVELS; k++) x[40 + k] = (k == level) ? 1.0 : 0.0;

    // 4. The MLP. The level picks the set of weights; the code is the same for both.
    float h1[CODEC_H1];
    float h2[CODEC_H2];
    float h3[CODEC_H3];
    int w = level >= CODEC_FAR ? WeightsFar : 0;           // index of the current layer's first weight
    int i;
    float sum;
    [loop] for (int a = 0; a < CODEC_H1; a++)
    {
        sum = 0.0;
        [loop] for (i = 0; i < CODEC_IN; i++) sum += Weights[w + a * CODEC_IN + i] * x[i];
        h1[a] = HardGelu(sum + Weights[w + CODEC_H1 * CODEC_IN + a]);
    }
    w += CODEC_H1 * CODEC_IN + CODEC_H1;
    [loop] for (int b = 0; b < CODEC_H2; b++)
    {
        sum = 0.0;
        [loop] for (i = 0; i < CODEC_H1; i++) sum += Weights[w + b * CODEC_H1 + i] * h1[i];
        h2[b] = HardGelu(sum + Weights[w + CODEC_H2 * CODEC_H1 + b]);
    }
    w += CODEC_H2 * CODEC_H1 + CODEC_H2;
    [loop] for (int d = 0; d < CODEC_H3; d++)
    {
        sum = 0.0;
        [loop] for (i = 0; i < CODEC_H2; i++) sum += Weights[w + d * CODEC_H2 + i] * h2[i];
        h3[d] = HardGelu(sum + Weights[w + CODEC_H3 * CODEC_H2 + d]);
    }
    w += CODEC_H3 * CODEC_H2 + CODEC_H3;
    [loop] for (int o = 0; o < CODEC_OUT; o++)
    {
        sum = 0.0;
        [loop] for (i = 0; i < CODEC_H3; i++) sum += Weights[w + o * CODEC_H3 + i] * h3[i];
        sum += Weights[w + CODEC_OUT * CODEC_H3 + o];
        // No activation on the output. Clamp to [0, 1] and round to the nearest 8-bit step.
        result[o] = floor(saturate(sum) * 255.0 + 0.5) / 255.0;
    }
}
