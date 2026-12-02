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
    public uint[] cells;        // one packed grid cell per uint, all grids one after another
    public float[] weights;     // every weight and bias, in file order
    public long latentBytes, weightBytes;   // file sizes: the bytes the bpp counts

    public double Bpp { get { return (latentBytes + weightBytes) * 8.0 / ((double)size * size); } }

    // The two parts of header.json this loader needs. Other fields are ignored.
    [Serializable] class Header { public Config cfg; public int size; public string weight_mode; public bool mip_chain; }
    [Serializable] class Config { public int ch; public int bits; public int low_bits; public int[] hidden; }

    public static CodecFile Load(string folder)
    {
        var header = JsonUtility.FromJson<Header>(File.ReadAllText(Path.Combine(folder, "header.json")));
        if (!header.mip_chain || header.weight_mode != "fp16")
            throw new InvalidDataException("expected a mip chain file with FP16 weights");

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
}
