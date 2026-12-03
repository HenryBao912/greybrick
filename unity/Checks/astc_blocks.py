"""The ASTC 4x4 block forms that the compressed texel cache writes, in Python: reference encoder, decoder and
writer of .astc files. unity/Assets/Shaders/AstcEncode.hlsl is the same encoder for the GPU.

Two block forms, both with one partition and a 4x4 weight grid:
  rgb   colour.        Endpoint mode 8 (LDR RGB, direct), one weight plane, 3-bit weights.
  la    two channels.  Endpoint mode 4 (LDR luminance and alpha, direct), two weight planes (the second one for
                       alpha), weights with 6 levels (one trit and one bit each), 6-bit endpoints. Used for the
                       normal (X in luminance, Y in alpha, as astcenc's normal mode) and for AO with roughness
                       (AO in luminance, roughness in alpha).
The rgb form has no trits or quints: every field is plain bits. The la form packs its weights five trits to a byte.
An earlier la form with 2-bit weights (4 levels, 8-bit endpoints) is kept as pack_la4 and encode_la4: it was
3 to 5 dB worse on real maps.
"""
import struct

import numpy as np

MODE_RGB = 0x053     # 4x4 weights, one plane, weight range 0..7
MODE_LA4 = 0x442     # 4x4 weights, two planes, weight range 0..3
MODE_LA = 0x443      # 4x4 weights, two planes, weight range 0..5
UNQUANT8 = np.array([0, 9, 18, 27, 37, 46, 55, 64])
UNQUANT4 = np.array([0, 21, 43, 64])
UNQUANT6 = np.array([0, 12, 25, 39, 52, 64])           # the six weights a decoder can make, in rising order
STORED6 = np.array([0, 2, 4, 5, 3, 1])                  # level (rising order) -> the number that is stored: trit * 2 + bit


def _trit_decode(t):
    """The five trits that the 8-bit number t stands for (the rule of the ASTC specification)."""
    bit = lambda i: (t >> i) & 1
    if (t >> 2) & 7 == 7:
        c = (((t >> 5) & 7) << 2) | (t & 3)
        t4 = t3 = 2
    else:
        c = t & 31
        if (t >> 5) & 3 == 3:
            t4, t3 = 2, bit(7)
        else:
            t4, t3 = bit(7), (t >> 5) & 3
    if c & 3 == 3:
        t2, t1, t0 = 2, (c >> 4) & 1, (((c >> 3) & 1) << 1) | (((c >> 2) & 1) & ~((c >> 3) & 1) & 1)
    elif (c >> 2) & 3 == 3:
        t2, t1, t0 = 2, 2, c & 3
    else:
        t2, t1, t0 = (c >> 4) & 1, (c >> 2) & 3, c & 3
    return t0, t1, t2, t3, t4


# TRIT_CODE[t0 + 3 t1 + 9 t2 + 27 t3 + 81 t4] = the smallest 8-bit number that decodes to those trits.
TRIT_CODE = np.full(243, -1, dtype=np.int64)
for _t in range(255, -1, -1):
    _q = _trit_decode(_t)
    if max(_q) <= 2:
        TRIT_CODE[_q[0] + 3 * _q[1] + 9 * _q[2] + 27 * _q[3] + 81 * _q[4]] = _t
assert TRIT_CODE.min() >= 0


def _pack(fields, weights, bits_per_weight):
    """fields: list of (value array (N,), first bit, bit count). weights: (N, count) in stream order."""
    n = weights.shape[0]
    lo = np.zeros(n, dtype=np.uint64)
    hi = np.zeros(n, dtype=np.uint64)
    for value, first, count in fields:
        value = value.astype(np.uint64)
        for b in range(count):
            bit = (value >> np.uint64(b)) & np.uint64(1)
            pos = first + b
            if pos < 64:
                lo |= bit << np.uint64(pos)
            else:
                hi |= bit << np.uint64(pos - 64)
    # The weight stream is stored from bit 127 downwards: stream bit i sits at block bit 127 - i.
    for j in range(weights.shape[1]):
        w = weights[:, j].astype(np.uint64)
        for b in range(bits_per_weight):
            pos = 127 - (j * bits_per_weight + b)
            bit = (w >> np.uint64(b)) & np.uint64(1)
            if pos < 64:
                lo |= bit << np.uint64(pos)
            else:
                hi |= bit << np.uint64(pos - 64)
    out = np.zeros((n, 16), dtype=np.uint8)
    for i in range(8):
        out[:, i] = (lo >> np.uint64(8 * i)) & np.uint64(255)
        out[:, 8 + i] = (hi >> np.uint64(8 * i)) & np.uint64(255)
    return out


def pack_rgb(e0, e1, weights):
    """e0, e1: (N, 3) uint8 with sum(e1) >= sum(e0). weights: (N, 16) in 0..7, texels row by row."""
    assert np.all(e1.sum(1).astype(int) >= e0.sum(1).astype(int)), "the decoder would apply blue contraction"
    n = e0.shape[0]
    fields = [(np.full(n, MODE_RGB), 0, 11), (np.zeros(n), 11, 2), (np.full(n, 8), 13, 4)]
    for c in range(3):
        fields.append((e0[:, c], 17 + 16 * c, 8))
        fields.append((e1[:, c], 25 + 16 * c, 8))
    return _pack(fields, weights, 3)


def pack_la(e0, e1, w_l, w_a):
    """e0, e1: (N, 2) endpoints as 6-bit numbers, luminance and alpha. w_l, w_a: (N, 16) levels 0..5 in rising order.

    32 weights = 6 groups of five and one group of two. A group is 13 bits: bit, two trit bits, bit, two trit bits,
    bit, one trit bit, bit, two trit bits, bit, one trit bit. The last group stops after 6 bits. 84 bits in all.
    """
    n = e0.shape[0]
    level = np.empty((n, 32), dtype=np.int64)
    level[:, 0::2] = w_l
    level[:, 1::2] = w_a
    stored = STORED6[level]
    stored = np.concatenate([stored, np.zeros((n, 3), dtype=np.int64)], axis=1)        # 35 = 7 groups of five
    stream = np.zeros((n, 91), dtype=np.int64)                                          # one bit per entry
    for g in range(7):
        v = stored[:, 5 * g:5 * g + 5]
        trit, low = v >> 1, v & 1
        code = TRIT_CODE[trit[:, 0] + 3 * trit[:, 1] + 9 * trit[:, 2] + 27 * trit[:, 3] + 81 * trit[:, 4]]
        order = [low[:, 0], code & 1, (code >> 1) & 1, low[:, 1], (code >> 2) & 1, (code >> 3) & 1, low[:, 2],
                 (code >> 4) & 1, low[:, 3], (code >> 5) & 1, (code >> 6) & 1, low[:, 4], (code >> 7) & 1]
        for i, bit in enumerate(order):
            stream[:, 13 * g + i] = bit
    assert np.all(stream[:, 84:] == 0), "the last group must fit in 6 bits"
    fields = [(np.full(n, MODE_LA), 0, 11), (np.zeros(n), 11, 2), (np.full(n, 4), 13, 4),
              (e0[:, 0], 17, 6), (e1[:, 0], 23, 6), (e0[:, 1], 29, 6), (e1[:, 1], 35, 6),
              (np.full(n, 3), 42, 2)]                     # the second plane is the alpha channel; the weights start at bit 44
    return _pack(fields, stream[:, :84], 1)


def pack_la4(e0, e1, w_l, w_a):
    """The earlier form. e0, e1: (N, 2) uint8 for luminance and alpha. w_l, w_a: (N, 16) in 0..3."""
    n = e0.shape[0]
    fields = [(np.full(n, MODE_LA4), 0, 11), (np.zeros(n), 11, 2), (np.full(n, 4), 13, 4),
              (e0[:, 0], 17, 8), (e1[:, 0], 25, 8), (e0[:, 1], 33, 8), (e1[:, 1], 41, 8),
              (np.full(n, 3), 62, 2)]                     # the second plane is the alpha channel
    weights = np.empty((n, 32), dtype=np.int64)
    weights[:, 0::2] = w_l
    weights[:, 1::2] = w_a
    return _pack(fields, weights, 2)


def _mix(e0, e1, w):
    """What astcenc's decoder gives for 8-bit endpoints and an unquantized weight 0..64, as 8-bit values: the top
    8 bits of the 16-bit result. (A GPU hands the 16-bit result to the sampler as a fraction; written to an 8-bit
    picture that is round(c / 257), which can be 1 more.)"""
    c = (e0.astype(np.int64) * 257 * (64 - w) + e1.astype(np.int64) * 257 * w + 32) >> 6
    return c >> 8


def decode_rgb(e0, e1, weights):
    w = UNQUANT8[weights]                                  # (N, 16)
    return np.stack([_mix(e0[:, c:c + 1], e1[:, c:c + 1], w) for c in range(3)], axis=-1).astype(np.uint8)


def expand6(e):
    """A 6-bit endpoint as the 8-bit number a decoder makes of it."""
    e = e.astype(np.int64)
    return (e << 2) | (e >> 4)


def decode_la(e0, e1, w_l, w_a):
    a0, a1 = expand6(e0), expand6(e1)
    return np.stack([_mix(a0[:, 0:1], a1[:, 0:1], UNQUANT6[w_l]), _mix(a0[:, 1:2], a1[:, 1:2], UNQUANT6[w_a])], axis=-1).astype(np.uint8)


def decode_la4(e0, e1, w_l, w_a):
    return np.stack([_mix(e0[:, 0:1], e1[:, 0:1], UNQUANT4[w_l]), _mix(e0[:, 1:2], e1[:, 1:2], UNQUANT4[w_a])], axis=-1).astype(np.uint8)


def encode_rgb(px):
    """px: (N, 16, 3) uint8. Returns e0, e1, weights. Endpoints: the ends of the block's colours along their main
    axis (4 steps of power iteration). Weights: the nearest of the 8 levels a decoder can make."""
    p = px.astype(np.float64)
    mean = p.mean(1, keepdims=True)
    d = p - mean
    cov = np.einsum("nic,nid->ncd", d, d)
    axis = cov[:, :, 0] + cov[:, :, 1] + cov[:, :, 2] + 1e-6          # start: the covariance times (1, 1, 1)
    for _ in range(4):
        axis = np.einsum("ncd,nd->nc", cov, axis)
        axis /= np.maximum(np.abs(axis).max(1, keepdims=True), 1e-20)
    length = np.sqrt((axis ** 2).sum(1, keepdims=True))
    axis = np.where(length > 1e-10, axis / np.maximum(length, 1e-20), 0.0)
    t = np.einsum("nic,nc->ni", d, axis)
    lo = mean[:, 0, :] + axis * t.min(1, keepdims=True)
    hi = mean[:, 0, :] + axis * t.max(1, keepdims=True)
    e0 = np.clip(np.floor(lo + 0.5), 0, 255).astype(np.int64)
    e1 = np.clip(np.floor(hi + 0.5), 0, 255).astype(np.int64)
    swap = e1.sum(1) < e0.sum(1)                                        # keep the decoder away from blue contraction
    e0[swap], e1[swap] = e1[swap].copy(), e0[swap].copy()
    # Weight: the position of each colour between the two endpoints as stored, then the nearest level.
    span = (e1 - e0).astype(np.float64)
    denom = np.maximum((span ** 2).sum(1, keepdims=True), 1e-9)
    f = np.einsum("nic,nc->ni", p - e0[:, None, :], span) / denom       # 0..1
    target = np.clip(f, 0.0, 1.0) * 64.0
    weights = np.abs(target[:, :, None] - UNQUANT8[None, None, :]).argmin(-1)
    return e0.astype(np.uint8), e1.astype(np.uint8), weights


def encode_la(px):
    """px: (N, 16, 2) uint8. Each channel by itself. Endpoints: its smallest and largest value as 6-bit numbers,
    the low one rounded down and the high one rounded up, so that every value lies between them. Weights: the
    nearest of the 6 levels a decoder can make."""
    p = px.astype(np.float64)
    lo = px.min(1).astype(np.int64)
    hi = px.max(1).astype(np.int64)
    e0 = np.clip((lo * 63) // 255, 0, 63)
    e1 = np.clip(-((-hi * 63) // 255), 0, 63)
    # Rounding down can still land above the value after the decoder's expansion; step once more if it does.
    e0 = np.where(expand6(e0) > lo, np.maximum(e0 - 1, 0), e0)
    e1 = np.where(expand6(e1) < hi, np.minimum(e1 + 1, 63), e1)
    a0, a1 = expand6(e0).astype(np.float64), expand6(e1).astype(np.float64)
    span = np.maximum((a1 - a0)[:, None, :], 1e-9)
    target = np.clip((p - a0[:, None, :]) / span, 0.0, 1.0) * 64.0
    w = np.abs(target[..., None] - UNQUANT6[None, None, None, :]).argmin(-1)
    return e0, e1, w[:, :, 0], w[:, :, 1]


def encode_la4(px):
    """The earlier form. px: (N, 16, 2) uint8. Each channel by itself: endpoints are its smallest and largest value."""
    p = px.astype(np.float64)
    e0 = px.min(1)
    e1 = px.max(1)
    span = np.maximum((e1.astype(np.float64) - e0)[:, None, :], 1e-9)
    target = (p - e0[:, None, :]) / span * 64.0
    w = np.abs(target[..., None] - UNQUANT4[None, None, None, :]).argmin(-1)
    return e0, e1, w[:, :, 0], w[:, :, 1]


def to_blocks(img):
    """(H, W, C) with H and W multiples of 4 -> (blocks, 16, C), blocks row by row, texels row by row."""
    h, w, c = img.shape
    return img.reshape(h // 4, 4, w // 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(-1, 16, c)


def from_blocks(blocks, h, w):
    c = blocks.shape[-1]
    return blocks.reshape(h // 4, w // 4, 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(h, w, c)


def write_astc(path, block_bytes, width, height):
    """block_bytes: (blocks, 16) uint8, blocks row by row from the top of the image."""
    header = struct.pack("<IBBB", 0x5CA1AB13, 4, 4, 1) + width.to_bytes(3, "little") + height.to_bytes(3, "little") + (1).to_bytes(3, "little")
    with open(path, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(block_bytes).tobytes())
