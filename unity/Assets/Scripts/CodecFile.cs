using System;
using System.IO;
using UnityEngine;

// A codec A file, read into arrays that can go straight to the GPU.
// The file is the folder written by ntc/mip_container.py:
//   header.json   size and config (not counted in bpp)
//   latents.bin   every grid cell, packed: grid 0 at 2 bits per latent, the smaller grids at 4 bits
//   weights.bin   the MLP as FP16, layer by layer: the weights (one row per neuron), then the biases
public class CodecFile
{
    public int size;            // level-0 texels per side (2048)
    public int levels;          // mip levels, down to 1x1 (12 for 2048)
    public int channels;        // latents per grid cell (8)
    public int bits, lowBits;   // bits per latent in grid 0, and in the smaller grids
    public int[] hidden;        // neurons in each hidden layer (64, 64)
    public int inputs;          // values the MLP reads per texel (56)
    public int[] gridSize;      // cells per side of each grid
    public int[] gridOffset;    // index of each grid's first cell in `cells`
    public uint[] cells;        // one packed grid cell per uint, all grids one after another (the loader check hashes this)
    public uint[] packed;       // what the GPU holds: grid 0 with two cells per uint, then the smaller grids, one cell per uint
    public float[] weights;     // every weight and bias, in file order
    public long latentBytes, weightBytes;   // file sizes: the bytes the bpp counts
    // The second recipe (v2, ntc/mip_layers_container.py). `packed` is then latents.bin itself as a stream of bits,
    // `weights` is the near decoder followed by the far decoder, and `cells` is not filled.
    public bool layered;        // true: a v2 file
    public Layer[] layers;      // v2: the layers of grids
    public int farFrom;         // v2: mip levels from this one up use the far decoder (0: one decoder)
    public int weightsFar;      // v2: index in `weights` of the far decoder's first weight
    public int layer1Start;     // v2: the bit of the stream where layer 1 of the grids starts
    public int layer0FineFrom;  // v3c: grids of layer 0 from this one on have twice the resolution (0: none, a v2 file)

    public double Bpp { get { return (latentBytes + weightBytes) * 8.0 / ((double)size * size); } }
    // GPU memory of the latents and the weights as uploaded: 4 bytes per uint of `packed` and per weight.
    public long GpuBytes { get { return (packed.Length + weights.Length) * 4L; } }

    // The two parts of header.json this loader needs. Other fields are ignored.
    [Serializable] class Header { public Config cfg; public int size; public string weight_mode; public bool mip_chain; public bool layered; }
    [Serializable] class Config { public int ch; public int bits; public int low_bits; public int[] hidden; public int[] hidden_far; public Layer[] layers; public int far_from; public bool center; public bool out_norm; }
    // One layer of grids of a v2 file: grid j is size >> (2j + shift) on a side; ch latents per cell; bits per latent
    // in the first grid and low_bits in the smaller grids; blend: the decoder reads a bilinear blend of the 4 cells.
    // fine_from (v3 files; 0 when the header does not have it): the grids from this one on have twice the side, so
    // a cell of them covers half as many texels. fine_bits: their bits per latent, if not low_bits.
    [Serializable] public class Layer { public int shift; public int ch; public int bits; public int low_bits; public bool blend; public int fine_from; public int fine_bits; }

    // Cells per side of grid j of a layer.
    public static int Side(int size, Layer layer, int j)
    {
        return Math.Max(1, size >> (2 * j + layer.shift - (layer.fine_from > 0 && j >= layer.fine_from ? 1 : 0)));
    }

    public static CodecFile Load(string folder)
    {
        var header = JsonUtility.FromJson<Header>(File.ReadAllText(Path.Combine(folder, "header.json")));
        if (!header.mip_chain || header.weight_mode != "fp16")
            throw new InvalidDataException("expected a mip chain file with FP16 weights");

        if (header.layered) return LoadLayered(folder, header);

        var f = new CodecFile();
        f.size = header.size;
        f.channels = header.cfg.ch;
        f.bits = header.cfg.bits;
        f.lowBits = header.cfg.low_bits;
        f.hidden = header.cfg.hidden;

        // Mip levels: 2048, 1024, ... 1.
        f.levels = 1;
        for (int s = f.size; s > 1; s /= 2) f.levels++;

        // Grid j serves mip levels 2j and 2j+1. Its side is size / 2^(2j+1), and at least 1.
        int grids = (f.levels + 1) / 2;
        f.gridSize = new int[grids];
        f.gridOffset = new int[grids];
        int total = 0;
        for (int j = 0; j < grids; j++)
        {
            f.gridSize[j] = Math.Max(1, f.size >> (2 * j + 1));
            f.gridOffset[j] = total;
            total += f.gridSize[j] * f.gridSize[j];
        }

        // Latents. A cell is `channels` latents, stored one after another, highest bits first.
        // Grid 0: 8 x 2 bits = 2 bytes per cell. Smaller grids: 8 x 4 bits = 4 bytes per cell.
        // Joining the bytes, first byte highest, gives one uint with latent 0 in the top bits.
        byte[] data = File.ReadAllBytes(Path.Combine(folder, "latents.bin"));
        f.latentBytes = data.Length;
        f.cells = new uint[total];
        int pos = 0;
        for (int j = 0; j < grids; j++)
        {
            int bytesPerCell = f.channels * (j == 0 ? f.bits : f.lowBits) / 8;
            int count = f.gridSize[j] * f.gridSize[j];
            for (int i = 0; i < count; i++)
            {
                uint code = 0;
                for (int b = 0; b < bytesPerCell; b++) code = (code << 8) | data[pos++];
                f.cells[f.gridOffset[j] + i] = code;
            }
        }
        if (pos != data.Length) throw new InvalidDataException("latents.bin has an unexpected size");

        // The GPU copy. A cell of grid 0 is 8 x 2 = 16 bits, so two of them fit in one uint: the even cell in the
        // high half, the odd cell in the low half. A cell of a smaller grid is 8 x 4 = 32 bits and keeps its uint.
        // That is the file's own size, rounded up to whole uints (CodecDecode.hlsl, ReadCell, reads it back).
        if (f.channels * f.bits != 16 || f.channels * f.lowBits != 32)
            throw new InvalidDataException("expected 16 bits per cell in grid 0 and 32 in the smaller grids");
        int cells0 = f.gridSize[0] * f.gridSize[0];
        int words0 = (cells0 + 1) / 2;
        f.packed = new uint[words0 + total - cells0];
        for (int i = 0; i < cells0; i++)
            f.packed[i >> 1] |= (i & 1) == 0 ? f.cells[i] << 16 : f.cells[i];
        for (int i = cells0; i < total; i++) f.packed[words0 + i - cells0] = f.cells[i];

        // Weights. FP16, low byte first. Every FP16 value is exact as a 32-bit float.
        byte[] raw = File.ReadAllBytes(Path.Combine(folder, "weights.bin"));
        f.weightBytes = raw.Length;
        f.weights = new float[raw.Length / 2];
        for (int i = 0; i < f.weights.Length; i++)
            f.weights[i] = Mathf.HalfToFloat((ushort)(raw[2 * i] | (raw[2 * i + 1] << 8)));

        // The MLP reads 4 cells, 12 position values and a one-hot mip level; it writes 8 channels.
        f.inputs = 4 * f.channels + 12 + f.levels;
        int expected = 0, width = f.inputs;
        foreach (int h in f.hidden) { expected += width * h + h; width = h; }
        expected += width * 8 + 8;
        if (expected != f.weights.Length) throw new InvalidDataException("weights.bin has an unexpected size");
        return f;
    }

    // FP16 values, low byte first, as 32-bit floats. Every FP16 value is exact as a 32-bit float.
    static float[] ReadHalves(string path, out long bytes)
    {
        byte[] raw = File.ReadAllBytes(path);
        bytes = raw.Length;
        var values = new float[raw.Length / 2];
        for (int i = 0; i < values.Length; i++) values[i] = Mathf.HalfToFloat((ushort)(raw[2 * i] | (raw[2 * i + 1] << 8)));
        return values;
    }

    // A v2 file. latents.bin is one stream of bits: for each layer its first grid at `bits` per latent, then its smaller
    // grids at `low_bits`; a cell is its latents one after another, highest bit first; no padding between the parts.
    // The GPU gets that stream as it is, 32 bits per uint with the first bit of the file in the highest bit, so the
    // decoder (CodecDecodeV2.hlsl, ReadBits) can read any cell with one or two reads.
    static CodecFile LoadLayered(string folder, Header header)
    {
        var f = new CodecFile();
        f.layered = true;
        f.size = header.size;
        f.layers = header.cfg.layers;
        f.hidden = header.cfg.hidden;
        f.farFrom = header.cfg.far_from;
        if (f.layers == null || f.layers.Length < 1) throw new InvalidDataException("a layered file without layers");
        if (header.cfg.center || header.cfg.out_norm) throw new InvalidDataException("the options center and out_norm are not supported");
        // A far decoder of another size than the near one (v3, v3s, v3sc) is not in the shader.
        int[] far = header.cfg.hidden_far;
        if (far != null && far.Length > 0 && !System.Linq.Enumerable.SequenceEqual(far, f.hidden))
            throw new InvalidDataException("a far decoder of another size than the near decoder is not supported");
        f.layer0FineFrom = f.layers[0].fine_from;
        f.channels = f.layers[0].ch;
        f.bits = f.layers[0].bits;
        f.lowBits = f.layers[0].low_bits;
        f.levels = 1;
        for (int s = f.size; s > 1; s /= 2) f.levels++;

        // The grids of layer 0, for the screen and the logs. Every layer has one grid per pair of mip levels.
        int grids = (f.levels + 1) / 2;
        f.gridSize = new int[grids];
        f.gridOffset = new int[grids];
        long streamBits = 0;
        f.inputs = 12 + f.levels;
        for (int l = 0; l < f.layers.Length; l++)
        {
            Layer layer = f.layers[l];
            if (l == 1) f.layer1Start = (int)streamBits;
            int low = layer.low_bits > 0 ? layer.low_bits : layer.bits;
            if (layer.fine_bits > 0 && layer.fine_bits != low) throw new InvalidDataException("finer grids with their own bit depth are not supported");
            long cells = 0;
            for (int j = 0; j < grids; j++)
            {
                int side = Side(f.size, layer, j);
                if (l == 0) { f.gridSize[j] = side; f.gridOffset[j] = (int)cells; }
                streamBits += (long)side * side * layer.ch * (j == 0 ? layer.bits : low);
                cells += (long)side * side;
            }
            f.inputs += layer.ch * (layer.blend ? 1 : 4);
        }

        byte[] data = File.ReadAllBytes(Path.Combine(folder, "latents.bin"));
        f.latentBytes = data.Length;
        if ((streamBits + 7) / 8 != data.Length) throw new InvalidDataException("latents.bin has an unexpected size");
        // One more uint at the end, so that a read of the last cell may touch the uint after it.
        f.packed = new uint[(data.Length + 3) / 4 + 1];
        for (int i = 0; i < data.Length; i++) f.packed[i >> 2] |= (uint)data[i] << (24 - 8 * (i & 3));

        long nearBytes, farBytes = 0;
        float[] near = ReadHalves(Path.Combine(folder, "weights.bin"), out nearBytes);
        int expected = 0, width = f.inputs;
        foreach (int h in f.hidden) { expected += width * h + h; width = h; }
        expected += width * 8 + 8;
        if (expected != near.Length) throw new InvalidDataException("weights.bin has an unexpected size");
        if (f.farFrom > 0)
        {
            float[] farWeights = ReadHalves(Path.Combine(folder, "weights_far.bin"), out farBytes);
            if (farWeights.Length != near.Length) throw new InvalidDataException("weights_far.bin has an unexpected size");
            f.weights = new float[near.Length + farWeights.Length];
            near.CopyTo(f.weights, 0);
            farWeights.CopyTo(f.weights, near.Length);
            f.weightsFar = near.Length;
        }
        else f.weights = near;
        f.weightBytes = nearBytes + farBytes;
        return f;
    }

    // "v3c" for a file with the finer grids, "v2" for a layered file without them, "first" for the first recipe.
    public string Recipe { get { return !layered ? "first" : layer0FineFrom > 0 ? "v3c" : "v2"; } }

    // True if this layered file has the shape that CodecDecodeV2.hlsl has written into it: the frozen v2 recipe, or
    // v3c, which is v2 with finer grids in layer 0 from grid 2 on (mip levels 4 and smaller).
    public bool IsFrozenV2()
    {
        return layered && size == 2048 && levels == 12 && inputs == 52 && farFrom == 2
            && hidden.Length == 3 && hidden[0] == 64 && hidden[1] == 48 && hidden[2] == 32 && layers.Length == 2
            && (layers[0].fine_from == 0 || layers[0].fine_from == 2) && layers[1].fine_from == 0
            && layers[0].shift == 1 && layers[0].ch == 6 && layers[0].bits == 2 && layers[0].low_bits == 4 && !layers[0].blend
            && layers[1].shift == 2 && layers[1].ch == 4 && layers[1].bits == 4 && layers[1].low_bits == 8 && layers[1].blend;
    }
}
