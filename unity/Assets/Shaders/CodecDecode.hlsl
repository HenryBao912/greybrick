// Codec A decoder: one texel of one mip level.
// Used twice: by CodecDecode.compute (decode at load) and by Wall.shader (the per-pixel mode).
// The same steps as MipCodec.features and the MLP in ntc/mips.py:
//   1. read the 4 neighbouring cells of the latent grid (8 latents each)
//   2. add 12 position values (where the texel sits inside the grid cells)
//   3. add the mip level as a one-hot input
//   4. run the small MLP: 56 -> 64 -> 64 -> 8
#ifndef CODEC_DECODE_INCLUDED
#define CODEC_DECODE_INCLUDED

// The second recipe (v2, ntc/mip_layers.py) has its own decoder with the same interface: DecodeTexel, Cells, Weights,
// TextureSize, CODEC_OUT, CODEC_LEVELS. CodecDecoder.cs turns the keyword on for a v2 file.
#if defined(CODEC_V2)
#include "CodecDecodeV2.hlsl"
#else

// Network shape. CodecDecoder.cs refuses a file that does not match.
#define CODEC_IN 56      // 4 cells x 8 latents + 12 position values + 12 mip levels
#define CODEC_HID 64     // neurons in each of the two hidden layers
#define CODEC_OUT 8      // colour 3, normal 3, roughness 1, AO 1
#define CODEC_LEVELS 12  // mip levels of a 2048 texture

// The packed grid cells, all grids one after another, as CodecFile.cs lays them out: grid 0 with two cells
// per uint (a cell is 8 latents x 2 bits = 16 bits; the even cell in the high half), then the smaller grids
// with one cell per uint (8 x 4 bits). That is the size of the file. A buffer and not a texture:
// codec A never needs the hardware to filter the latents (the decoder reads the 4 neighbours
// itself), and a buffer is simpler. (Unity also refuses integer textures for sampling here.)
StructuredBuffer<uint> Cells;
// Layer 1 weights then biases, layer 2 weights then biases, layer 3 weights then biases.
StructuredBuffer<float> Weights;
int TextureSize;   // level-0 texels per side (2048)
int Bits;          // bits per latent in grid 0 (2)
int LowBits;       // bits per latent in the smaller grids (4)

// Grid j serves mip levels 2j and 2j+1. Its side is TextureSize / 2^(2j+1), at least 1.
int GridSide(int j)
{
    return max(1, TextureSize >> (2 * j + 1));
}

// Index of grid j's first cell: the cell counts of the grids before it.
int GridStart(int j)
{
    int start = 0;
    for (int i = 0; i < j; i++) start += GridSide(i) * GridSide(i);
    return start;
}

// Cell `index` of grid j. start = GridStart(j), the number of cells in the grids before it.
uint ReadCell(int j, int start, int index)
{
    if (j == 0)
    {
        uint word = Cells[index >> 1];
        return (index & 1) == 0 ? word >> 16 : word & 0xFFFFu;
    }
    int cells0 = GridSide(0) * GridSide(0);
    return Cells[(cells0 + 1) / 2 + start - cells0 + index];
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

    // 1. Latents. On an even level a grid cell covers 2x2 texels, on an odd level one texel.
    int j = level / 2;
    int side = GridSide(j);
    int start = GridStart(j);
    bool two = (level % 2) == 0;
    // Top-left of the 4 cells. Even level: floor((t - 1) / 2), the cells a bilinear lookup would use.
    int x0 = two ? (t.x + 1) / 2 - 1 : t.x;
    int y0 = two ? (t.y + 1) / 2 - 1 : t.y;
    // Clamp at the edges of the grid.
    int xa = max(x0, 0), xb = min(x0 + 1, side - 1);
    int ya = max(y0, 0), yb = min(y0 + 1, side - 1);
    int2 corner[4] = { int2(xa, ya), int2(xb, ya), int2(xa, yb), int2(xb, yb) };

    int bits = (j == 0) ? Bits : LowBits;
    uint top = (1u << bits) - 1u;                         // largest code: 3 or 15. Also the bit mask.
    for (int c = 0; c < 4; c++)
    {
        uint code = ReadCell(j, start, corner[c].y * side + corner[c].x);
        for (int n = 0; n < 8; n++)
        {
            uint q = (code >> (bits * (7 - n))) & top;    // latent 0 sits in the highest bits
            x[8 * c + n] = float(q) / float(top);         // dequantize: code -> value in [0, 1]
        }
    }

    // 2. Position: triangle waves over 8, 4 and 2 texels, in x and y, two phases each.
    float period = 8.0;
    for (int s = 0; s < 3; s++)
    {
        float tx = float(t.x) / period;
        float ty = float(t.y) / period;
        x[32 + 4 * s + 0] = Triangle(tx);
        x[32 + 4 * s + 1] = Triangle(tx + 0.25);
        x[32 + 4 * s + 2] = Triangle(ty);
        x[32 + 4 * s + 3] = Triangle(ty + 0.25);
        period *= 0.5;
    }

    // 3. Mip level, one-hot: tells the MLP which level it is decoding.
    for (int k = 0; k < CODEC_LEVELS; k++) x[44 + k] = (k == level) ? 1.0 : 0.0;

    // 4. The MLP. Each neuron: sum of weight * input, plus bias, then the activation.
    float h1[CODEC_HID];
    float h2[CODEC_HID];
    int w = 0;                                            // index of the current layer's first weight
    for (int a = 0; a < CODEC_HID; a++)
    {
        float sum = 0.0;
        for (int i = 0; i < CODEC_IN; i++) sum += Weights[w + a * CODEC_IN + i] * x[i];
        h1[a] = HardGelu(sum + Weights[w + CODEC_HID * CODEC_IN + a]);
    }
    w += CODEC_HID * CODEC_IN + CODEC_HID;
    for (int b = 0; b < CODEC_HID; b++)
    {
        float sum = 0.0;
        for (int i = 0; i < CODEC_HID; i++) sum += Weights[w + b * CODEC_HID + i] * h1[i];
        h2[b] = HardGelu(sum + Weights[w + CODEC_HID * CODEC_HID + b]);
    }
    w += CODEC_HID * CODEC_HID + CODEC_HID;
    for (int o = 0; o < CODEC_OUT; o++)
    {
        float sum = 0.0;
        for (int i = 0; i < CODEC_HID; i++) sum += Weights[w + o * CODEC_HID + i] * h2[i];
        sum += Weights[w + CODEC_OUT * CODEC_HID + o];
        // No activation on the output. Clamp to [0, 1] and round to the nearest 8-bit step,
        // because a decoded texel is an 8-bit value.
        result[o] = floor(saturate(sum) * 255.0 + 0.5) / 255.0;
    }
}

#endif   // CODEC_V2

#endif
