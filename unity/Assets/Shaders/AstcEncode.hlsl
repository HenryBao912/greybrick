// ASTC 4x4 blocks made on the GPU, for the compressed texel cache. Two block forms, both with one partition and a
// 4x4 weight grid. unity/Checks/astc_blocks.py is the same encoder in Python, with a decoder; its blocks were
// checked against astcenc's decoder.
//   EncodeRgb   colour. Endpoint mode 8 (LDR RGB, direct), 8-bit endpoints, one weight plane, 3-bit weights.
//   EncodeLa    two channels. Endpoint mode 4 (LDR luminance and alpha, direct), 6-bit endpoints, two weight
//               planes (the second one is alpha), weights with 6 levels (one trit and one bit each).
// A block is 128 bits: x holds bits 0 to 31, y 32 to 63, z 64 to 95, w 96 to 127.
#ifndef ASTC_ENCODE_INCLUDED
#define ASTC_ENCODE_INCLUDED

// Writes the low `count` bits of `value` at block bits first .. first + count - 1.
void AstcSetBit(inout uint4 block, uint bit, int pos)
{
    uint mask = (bit & 1u) << (pos & 31);
    int word = pos >> 5;
    if (word == 0) block.x |= mask;
    else if (word == 1) block.y |= mask;
    else if (word == 2) block.z |= mask;
    else block.w |= mask;
}

void AstcPut(inout uint4 block, uint value, int first, int count)
{
    for (int i = 0; i < count; i++) AstcSetBit(block, value >> i, first + i);
}

// The weights are stored from the top of the block downwards: bit i of the weight stream sits at block bit 127 - i.
void AstcPutTop(inout uint4 block, uint bit, int index)
{
    AstcSetBit(block, bit, 127 - index);
}

// The weights a decoder can make from a 3-bit number, of 64.
static const float AstcLevels8[8] = { 0.0, 9.0, 18.0, 27.0, 37.0, 46.0, 55.0, 64.0 };
// The six weights of the two-plane form, in rising order, and the number that is stored for each (trit * 2 + bit).
static const float AstcLevels6[6] = { 0.0, 12.0, 25.0, 39.0, 52.0, 64.0 };
static const uint AstcStored6[6] = { 0u, 2u, 4u, 5u, 3u, 1u };
// Five trits in 8 bits: AstcTritCode[t0 + 3 t1 + 9 t2 + 27 t3 + 81 t4].
static const uint AstcTritCode[243] = {
    0, 1, 2, 4, 5, 6, 8, 9, 10, 16, 17, 18, 20, 21, 22, 24, 25, 26, 3, 7, 11, 19, 23, 27, 12, 13, 14,
    32, 33, 34, 36, 37, 38, 40, 41, 42, 48, 49, 50, 52, 53, 54, 56, 57, 58, 35, 39, 43, 51, 55, 59, 44, 45, 46,
    64, 65, 66, 68, 69, 70, 72, 73, 74, 80, 81, 82, 84, 85, 86, 88, 89, 90, 67, 71, 75, 83, 87, 91, 76, 77, 78,
    128, 129, 130, 132, 133, 134, 136, 137, 138, 144, 145, 146, 148, 149, 150, 152, 153, 154, 131, 135, 139, 147, 151, 155, 140, 141, 142,
    160, 161, 162, 164, 165, 166, 168, 169, 170, 176, 177, 178, 180, 181, 182, 184, 185, 186, 163, 167, 171, 179, 183, 187, 172, 173, 174,
    192, 193, 194, 196, 197, 198, 200, 201, 202, 208, 209, 210, 212, 213, 214, 216, 217, 218, 195, 199, 203, 211, 215, 219, 204, 205, 206,
    96, 97, 98, 100, 101, 102, 104, 105, 106, 112, 113, 114, 116, 117, 118, 120, 121, 122, 99, 103, 107, 115, 119, 123, 108, 109, 110,
    224, 225, 226, 228, 229, 230, 232, 233, 234, 240, 241, 242, 244, 245, 246, 248, 249, 250, 227, 231, 235, 243, 247, 251, 236, 237, 238,
    28, 29, 30, 60, 61, 62, 92, 93, 94, 156, 157, 158, 188, 189, 190, 220, 221, 222, 31, 63, 95, 159, 191, 223, 124, 125, 126
};

// px: the 16 texels of the block, row by row, as 8-bit values (0 to 255).
// Endpoints: the ends of the block's colours along their main axis (4 steps of power iteration).
// Weights: the nearest of the 8 levels a decoder can make.
uint4 EncodeRgb(float3 px[16])
{
    int i;
    float3 mean = 0.0;
    for (i = 0; i < 16; i++) mean += px[i];
    mean /= 16.0;
    float3 c0 = 0.0, c1 = 0.0, c2 = 0.0;                 // the rows of the covariance matrix
    for (i = 0; i < 16; i++)
    {
        float3 d = px[i] - mean;
        c0 += d.x * d; c1 += d.y * d; c2 += d.z * d;
    }
    float3 axis = c0 + c1 + c2 + 1e-6;
    for (i = 0; i < 4; i++)
    {
        axis = float3(dot(c0, axis), dot(c1, axis), dot(c2, axis));
        axis /= max(max(abs(axis.x), max(abs(axis.y), abs(axis.z))), 1e-20);
    }
    float len = length(axis);
    axis = len > 1e-10 ? axis / len : 0.0;
    float lo = 1e30, hi = -1e30;
    for (i = 0; i < 16; i++)
    {
        float t = dot(px[i] - mean, axis);
        lo = min(lo, t); hi = max(hi, t);
    }
    float3 e0 = clamp(floor(mean + axis * lo + 0.5), 0.0, 255.0);
    float3 e1 = clamp(floor(mean + axis * hi + 0.5), 0.0, 255.0);
    // If the second endpoint has the smaller sum, a decoder reads the block in another way (blue contraction).
    if (e1.x + e1.y + e1.z < e0.x + e0.y + e0.z) { float3 s = e0; e0 = e1; e1 = s; }

    uint4 block = 0u;
    AstcPut(block, 0x053u, 0, 11);                        // 4x4 weights, one plane, weights 0..7
    AstcPut(block, 8u, 13, 4);                            // one partition (bits 11, 12 = 0), endpoint mode 8
    uint3 a = (uint3)e0, b = (uint3)e1;
    AstcPut(block, a.x, 17, 8); AstcPut(block, b.x, 25, 8);
    AstcPut(block, a.y, 33, 8); AstcPut(block, b.y, 41, 8);
    AstcPut(block, a.z, 49, 8); AstcPut(block, b.z, 57, 8);

    float3 span = e1 - e0;
    float denom = max(dot(span, span), 1e-9);
    for (i = 0; i < 16; i++)
    {
        float target = saturate(dot(px[i] - e0, span) / denom) * 64.0;
        uint best = 0u;
        float bestError = 1e30;
        for (uint k = 0u; k < 8u; k++)
        {
            float e = abs(target - AstcLevels8[k]);
            if (e < bestError) { bestError = e; best = k; }
        }
        AstcPutTop(block, best, 3 * i);
        AstcPutTop(block, best >> 1, 3 * i + 1);
        AstcPutTop(block, best >> 2, 3 * i + 2);
    }
    return block;
}

// A 6-bit endpoint as the 8-bit number a decoder makes of it.
float AstcExpand6(float e)
{
    return e * 4.0 + floor(e / 16.0);
}

// One channel of the two-plane form: its two 6-bit endpoints (the low one at or under the smallest value, the high
// one at or over the largest) and, for each texel, the number that is stored for the nearest of the 6 levels.
void AstcChannel6(float v[16], out uint e0, out uint e1, out uint stored[16])
{
    int i;
    float lo = 255.0, hi = 0.0;
    for (i = 0; i < 16; i++) { lo = min(lo, v[i]); hi = max(hi, v[i]); }
    float a = clamp(floor(lo * 63.0 / 255.0), 0.0, 63.0);
    float b = clamp(ceil(hi * 63.0 / 255.0), 0.0, 63.0);
    if (AstcExpand6(a) > lo) a = max(a - 1.0, 0.0);
    if (AstcExpand6(b) < hi) b = min(b + 1.0, 63.0);
    float first = AstcExpand6(a), span = max(AstcExpand6(b) - first, 1e-9);
    for (i = 0; i < 16; i++)
    {
        float target = saturate((v[i] - first) / span) * 64.0;
        uint best = 0u;
        float bestError = 1e30;
        for (uint k = 0u; k < 6u; k++)
        {
            float e = abs(target - AstcLevels6[k]);
            if (e < bestError) { bestError = e; best = k; }
        }
        stored[i] = AstcStored6[best];
    }
    e0 = (uint)a;
    e1 = (uint)b;
}

// l, a: the 16 texels of the block, row by row, as 8-bit values. A decoder returns l in red, green and blue.
uint4 EncodeLa(float l[16], float a[16])
{
    uint l0, l1, a0, a1;
    uint sl[16], sa[16];
    AstcChannel6(l, l0, l1, sl);
    AstcChannel6(a, a0, a1, sa);

    uint4 block = 0u;
    AstcPut(block, 0x443u, 0, 11);                        // 4x4 weights, two planes, weights 0..5
    AstcPut(block, 4u, 13, 4);                            // one partition, endpoint mode 4
    AstcPut(block, l0, 17, 6); AstcPut(block, l1, 23, 6);
    AstcPut(block, a0, 29, 6); AstcPut(block, a1, 35, 6);
    AstcPut(block, 3u, 42, 2);                            // the second plane is the alpha channel

    // 32 weights, luminance and alpha in turn: 6 groups of five and one group of two. A group is 13 bits:
    // bit, 2 trit bits, bit, 2 trit bits, bit, 1 trit bit, bit, 2 trit bits, bit, 1 trit bit. The last group
    // stops after 6 bits. 84 bits, from bit 127 down to bit 44.
    for (int g = 0; g < 7; g++)
    {
        uint v[5];
        for (int j = 0; j < 5; j++)
        {
            int n = 5 * g + j;                            // weight number in the stream
            int texel = min(n >> 1, 15);
            v[j] = n >= 32 ? 0u : ((n & 1) == 0 ? sl[texel] : sa[texel]);
        }
        uint code = AstcTritCode[(v[0] >> 1) + 3u * (v[1] >> 1) + 9u * (v[2] >> 1) + 27u * (v[3] >> 1) + 81u * (v[4] >> 1)];
        int base = 13 * g;
        AstcPutTop(block, v[0], base);
        AstcPutTop(block, code, base + 1);
        AstcPutTop(block, code >> 1, base + 2);
        AstcPutTop(block, v[1], base + 3);
        AstcPutTop(block, code >> 2, base + 4);
        AstcPutTop(block, code >> 3, base + 5);
        if (g == 6) break;                                // the last group has only two weights
        AstcPutTop(block, v[2], base + 6);
        AstcPutTop(block, code >> 4, base + 7);
        AstcPutTop(block, v[3], base + 8);
        AstcPutTop(block, code >> 5, base + 9);
        AstcPutTop(block, code >> 6, base + 10);
        AstcPutTop(block, v[4], base + 11);
        AstcPutTop(block, code >> 7, base + 12);
    }
    return block;
}

#endif
