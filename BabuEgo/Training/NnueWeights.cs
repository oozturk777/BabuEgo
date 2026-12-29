using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace BabuEgo;

// One number for every weight and bias of the network. The same type holds the weights themselves,
// their gradients (summed over a batch) and Adam's M and V, so every weight, its gradient, M and V
// have the same name and place. The engine loads the weights from the network file (EvalNnue).
//
//   input (768, sparse) --InputWeights--> H1 (two accumulators: side to move, other side)
//   H1 stm --H2WeightsStm--+
//                          +--> H2 --H3Weights--> H3 --OutputWeights--> output
//   H1 notStm --H2WeightsNotStm--+
//
// Matrices are stored as rows: Weights[to][from]; InputWeights[input][H1] (one row per input,
// so an active input adds one row to the accumulator).
//
// All numbers are inside the struct (inline arrays, no heap arrays), so "in NnueWeights" really is
// read-only. It is big (about 200 KB with H1 = 32), therefore:
//   - keep it in a static field or a class field, never in a local variable (the stack is about 1 MB),
//   - pass it with in / ref / out, never by value (that copies everything),
//   - methods that only read are marked readonly: on an "in" parameter any other method would
//     silently work on a copy.
public struct NnueWeights
{
    // The order of the fields is the order in the network file (NnueFile)
    public InlineArrayNnueInputs<InlineArrayNnueH1<double>> InputWeights;
    public InlineArrayNnueH1<double> InputBias;

    public InlineArrayNnueH2<InlineArrayNnueH1<double>> H2WeightsStm;
    public InlineArrayNnueH2<InlineArrayNnueH1<double>> H2WeightsNotStm;
    public InlineArrayNnueH2<double> H2Bias;

    public InlineArrayNnueH3<InlineArrayNnueH2<double>> H3Weights;
    public InlineArrayNnueH3<double> H3Bias;

    public InlineArrayNnueH3<double> OutputWeights;
    public double OutputBias;

    // How many doubles the struct holds
    public static int Count => Unsafe.SizeOf<NnueWeights>() / sizeof(double);

    // All numbers in one row, in field order (every field consists of doubles, without gaps)
    [UnscopedRef]
    public Span<double> Values()
    {
        return MemoryMarshal.CreateSpan(ref Unsafe.As<NnueWeights, double>(ref this), Count);
    }

    // The same, only to read
    [UnscopedRef]
    public readonly ReadOnlySpan<double> ReadValues()
    {
        return MemoryMarshal.CreateReadOnlySpan(ref Unsafe.As<NnueWeights, double>(ref Unsafe.AsRef(in this)), Count);
    }

    // All values to 0 (used for the gradients before every batch)
    public void Clear()
    {
        Values().Clear();
    }

    // Random start: uniform in ±limit, biases 0.
    // Input layer: about 17 inputs are active per perspective, the limit keeps most H1 values inside 0..1.
    // Hidden layers: He uniform, sqrt(6 / inputs of the layer).
    public void Randomize(int seed)
    {
        var random = new Random(seed);

        double inputLimit = Math.Sqrt(1.0 / NnueConfig.MaxPieces);
        double h2Limit = Math.Sqrt(6.0 / (2 * NnueConfig.H1));
        double h3Limit = Math.Sqrt(6.0 / NnueConfig.H2);
        double outputLimit = Math.Sqrt(6.0 / NnueConfig.H3);

        Clear();

        for (int input = 0; input < NnueConfig.Inputs; input++)
        {
            Fill(InputWeights[input], random, inputLimit);
        }

        for (int y = 0; y < NnueConfig.H2; y++)
        {
            Fill(H2WeightsStm[y], random, h2Limit);
        }

        for (int y = 0; y < NnueConfig.H2; y++)
        {
            Fill(H2WeightsNotStm[y], random, h2Limit);
        }

        for (int x = 0; x < NnueConfig.H3; x++)
        {
            Fill(H3Weights[x], random, h3Limit);
        }

        Fill(OutputWeights, random, outputLimit);
    }

    // Keeps the H1 weights and biases small enough for an int16 accumulator in the engine
    public void ClipInputWeights(double weightLimit, double biasLimit)
    {
        for (int input = 0; input < NnueConfig.Inputs; input++)
        {
            Clip(InputWeights[input], weightLimit);
        }

        Clip(InputBias, biasLimit);
    }

    // Keeps the weights that become int8 in the engine (H2, H3, output) inside ±limit
    public void ClipHiddenWeights(double limit)
    {
        for (int y = 0; y < NnueConfig.H2; y++)
        {
            Clip(H2WeightsStm[y], limit);
            Clip(H2WeightsNotStm[y], limit);
        }

        for (int x = 0; x < NnueConfig.H3; x++)
        {
            Clip(H3Weights[x], limit);
        }

        Clip(OutputWeights, limit);
    }

    private static void Clip(Span<double> row, double limit)
    {
        for (int i = 0; i < row.Length; i++)
        {
            row[i] = Math.Clamp(row[i], -limit, limit);
        }

    }

    private static void Fill(Span<double> row, Random random, double limit)
    {
        for (int i = 0; i < row.Length; i++)
        {
            row[i] = (random.NextDouble() * 2.0 - 1.0) * limit;
        }

    }
}
