using System.Reflection;
using System.Runtime.InteropServices;

namespace BabuEgo;

// The network's weights as the engine uses them (EvalNnue): integers.
// The trainer has the same weights as double (NnueWeights); Load reads its file and converts them.
//
// Integer = real value × scale. The scales come from the largest weights of the loaded network:
//   H1:             weights and biases int16, scale = (32767 / 33) / max(|w|, |b|). 32 pieces and the bias are
//                   33 numbers, so their sum (the accumulator) always fits into an int16,
//   H2, H3, output: weights int8, scale = 127 / max|w|; biases and sums int32.
// The output of H1, H2 and H3 after CReLU is 0 ... 127 for the real 0 ... 1. So a sum in H2, H3 and the
// output has the scale 127 × weight scale, and the biases are stored with the same scale.
public sealed class Network
{
    public const int ActivatedMax = 127;       // stands for 1.0 after CReLU
    public const int OutputShift = 24;         // output: sum × multiplier >> 24
    private const int CReLUShift = 15;         // H1, H2, H3: fixed by the instruction (pmulhrsw)

    // SIMD.CReLU first limits the int32 sums of H2 and H3 to int16. The limit must still be 127 or more
    // after the division by the scale.
    private const double MaxHiddenScale = (double)short.MaxValue / ActivatedMax;   // 258

    public short[][] InputWeights = Array.Empty<short[]>();
    public short[] InputBias = Array.Empty<short>();
    public sbyte[][] H2WeightsStm = Array.Empty<sbyte[]>();
    public sbyte[][] H2WeightsNotStm = Array.Empty<sbyte[]>();
    public int[] H2Bias = Array.Empty<int>();
    public sbyte[][] H3Weights = Array.Empty<sbyte[]>();
    public int[] H3Bias = Array.Empty<int>();
    public sbyte[] OutputWeights = Array.Empty<sbyte>();
    public int OutputBias;

    // From a layer's sum to its output: a division by the scale, done as multiply and shift
    public short H1Multiplier;      // × 127 / H1 scale
    public short H2Multiplier;      // / H2 scale
    public short H3Multiplier;      // / H3 scale
    public int OutputMultiplier;    // × 400 / (127 × output scale): centipawns

    private static NnueWeights trained;   // the file's doubles while loading; static: too big for the stack

    // Reads a YNN0 file; throws if the file is missing or does not fit this build
    public static Network Load(string path)
    {
        NnueFile.Load(path, out trained);
        return FromTrained();
    }

    // Name of the network file inside the exe (put there by the build from Net\); "" if there is none
    public static string EmbeddedName()
    {
        foreach (string name in Assembly.GetExecutingAssembly().GetManifestResourceNames())
        {
            if (name.EndsWith(".nnue", StringComparison.OrdinalIgnoreCase))
            {
                return name;
            }
        }

        return "";
    }

    // Reads the network inside the exe; 'name' comes from EmbeddedName
    public static Network LoadEmbedded(string name)
    {
        using Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(name)
                              ?? throw new FileNotFoundException($"no embedded network {name}");
        NnueFile.Load(stream, name, out trained);
        return FromTrained();
    }

    // The doubles just read, as integers
    private static Network FromTrained()
    {
        double inputWeightsMax = MaxAbs<InlineArrayNnueH1<double>>(trained.InputWeights);
        double inputBiasMax = MaxAbs<double>(trained.InputBias);
        double h2StmMax = MaxAbs<InlineArrayNnueH1<double>>(trained.H2WeightsStm);
        double h2NotStmMax = MaxAbs<InlineArrayNnueH1<double>>(trained.H2WeightsNotStm);
        double h3Max = MaxAbs<InlineArrayNnueH2<double>>(trained.H3Weights);
        double outputMax = MaxAbs<double>(trained.OutputWeights);

        double h1Scale = (double)short.MaxValue / (NnueConfig.MaxPieces + 1) / Math.Max(inputWeightsMax, inputBiasMax);
        double h2Scale = Math.Min(sbyte.MaxValue / Math.Max(h2StmMax, h2NotStmMax), MaxHiddenScale);
        double h3Scale = Math.Min(sbyte.MaxValue / h3Max, MaxHiddenScale);
        double outputScale = sbyte.MaxValue / outputMax;

        return new Network
        {
            InputWeights = RowsToShort<InlineArrayNnueH1<double>>(trained.InputWeights, h1Scale),
            InputBias = ToShort(trained.InputBias, h1Scale),
            H2WeightsStm = RowsToSbyte<InlineArrayNnueH1<double>>(trained.H2WeightsStm, h2Scale),
            H2WeightsNotStm = RowsToSbyte<InlineArrayNnueH1<double>>(trained.H2WeightsNotStm, h2Scale),
            H2Bias = ToInt(trained.H2Bias, ActivatedMax * h2Scale),
            H3Weights = RowsToSbyte<InlineArrayNnueH2<double>>(trained.H3Weights, h3Scale),
            H3Bias = ToInt(trained.H3Bias, ActivatedMax * h3Scale),
            OutputWeights = ToSbyte(trained.OutputWeights, outputScale),
            OutputBias = (int)Math.Round(trained.OutputBias * ActivatedMax * outputScale),

            // 'checked': a network whose weights are too large for the multiplier is refused, not played wrong
            H1Multiplier = checked((short)Math.Round(ActivatedMax / h1Scale * (1 << CReLUShift))),
            H2Multiplier = checked((short)Math.Round(1.0 / h2Scale * (1 << CReLUShift))),
            H3Multiplier = checked((short)Math.Round(1.0 / h3Scale * (1 << CReLUShift))),
            OutputMultiplier = checked((int)Math.Round(NnueConfig.OutputScale / (ActivatedMax * outputScale) * (1 << OutputShift)))
        };
    }

    // The largest |value|; TRow is double or a row of doubles
    private static double MaxAbs<TRow>(ReadOnlySpan<TRow> rows) where TRow : struct
    {
        double max = 0.0;
        foreach (double value in MemoryMarshal.Cast<TRow, double>(rows))
        {
            max = Math.Max(max, Math.Abs(value));
        }

        return max;
    }

    // H1: the fraction is dropped (toward zero), so 33 numbers never add up to more than 32767
    private static short[] ToShort(ReadOnlySpan<double> values, double scale)
    {
        var result = new short[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            result[i] = (short)(values[i] * scale);
        }

        return result;
    }

    private static sbyte[] ToSbyte(ReadOnlySpan<double> values, double scale)
    {
        var result = new sbyte[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            result[i] = (sbyte)Math.Round(values[i] * scale);
        }

        return result;
    }

    private static int[] ToInt(ReadOnlySpan<double> values, double scale)
    {
        var result = new int[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            result[i] = (int)Math.Round(values[i] * scale);
        }

        return result;
    }

    // A matrix: every row (TRow, a struct of doubles) to an integer array
    private static short[][] RowsToShort<TRow>(ReadOnlySpan<TRow> rows, double scale) where TRow : struct
    {
        var result = new short[rows.Length][];
        for (int i = 0; i < rows.Length; i++)
        {
            result[i] = ToShort(MemoryMarshal.Cast<TRow, double>(rows.Slice(i, 1)), scale);
        }

        return result;
    }

    private static sbyte[][] RowsToSbyte<TRow>(ReadOnlySpan<TRow> rows, double scale) where TRow : struct
    {
        var result = new sbyte[rows.Length][];
        for (int i = 0; i < rows.Length; i++)
        {
            result[i] = ToSbyte(MemoryMarshal.Cast<TRow, double>(rows.Slice(i, 1)), scale);
        }

        return result;
    }
}
