using System.Reflection;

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

    public short[][] InputWeights = Array.Empty<short[]>();
    public short[] InputBias = Array.Empty<short>();
    public sbyte[][] H2WeightsStm = Array.Empty<sbyte[]>();
    public sbyte[][] H2WeightsNotStm = Array.Empty<sbyte[]>();
    public int[] H2Bias = Array.Empty<int>();
    public sbyte[][] H3Weights = Array.Empty<sbyte[]>();
    public int[] H3Bias = Array.Empty<int>();
    public sbyte[] OutputWeights = Array.Empty<sbyte>();
    public int OutputBias;

    // From a layer's sum to its output: sum × multiplier (a division by the scale)
    public float H1Multiplier;      // 127 / H1 scale
    public float H2Multiplier;      // 1 / H2 scale
    public float H3Multiplier;      // 1 / H3 scale
    public int OutputMultiplier;    // 400 / (127 × output scale), × 2^24: centipawns = sum × multiplier >> 24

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
        // The largest |weight| of every layer
        double h1Max = MaxAbs(trained.InputBias);
        for (int input = 0; input < NnueConfig.Inputs; input++)
        {
            h1Max = Math.Max(h1Max, MaxAbs(trained.InputWeights[input]));
        }

        double h2Max = 0.0;
        for (int y = 0; y < NnueConfig.H2; y++)
        {
            h2Max = Math.Max(h2Max, MaxAbs(trained.H2WeightsStm[y]));
            h2Max = Math.Max(h2Max, MaxAbs(trained.H2WeightsNotStm[y]));
        }

        double h3Max = 0.0;
        for (int x = 0; x < NnueConfig.H3; x++)
        {
            h3Max = Math.Max(h3Max, MaxAbs(trained.H3Weights[x]));
        }

        double outputMax = MaxAbs(trained.OutputWeights);

        // The scales
        double h1Scale = (double)short.MaxValue / (NnueConfig.MaxPieces + 1) / h1Max;
        double h2Scale = sbyte.MaxValue / h2Max;
        double h3Scale = sbyte.MaxValue / h3Max;
        double outputScale = sbyte.MaxValue / outputMax;

        // The weights and biases as integers
        var network = new Network();

        network.InputWeights = new short[NnueConfig.Inputs][];
        for (int input = 0; input < NnueConfig.Inputs; input++)
        {
            network.InputWeights[input] = ToShort(trained.InputWeights[input], h1Scale);
        }

        network.InputBias = ToShort(trained.InputBias, h1Scale);

        network.H2WeightsStm = new sbyte[NnueConfig.H2][];
        network.H2WeightsNotStm = new sbyte[NnueConfig.H2][];
        for (int y = 0; y < NnueConfig.H2; y++)
        {
            network.H2WeightsStm[y] = ToSbyte(trained.H2WeightsStm[y], h2Scale);
            network.H2WeightsNotStm[y] = ToSbyte(trained.H2WeightsNotStm[y], h2Scale);
        }

        network.H2Bias = ToInt(trained.H2Bias, ActivatedMax * h2Scale);

        network.H3Weights = new sbyte[NnueConfig.H3][];
        for (int x = 0; x < NnueConfig.H3; x++)
        {
            network.H3Weights[x] = ToSbyte(trained.H3Weights[x], h3Scale);
        }

        network.H3Bias = ToInt(trained.H3Bias, ActivatedMax * h3Scale);

        network.OutputWeights = ToSbyte(trained.OutputWeights, outputScale);
        network.OutputBias = (int)Math.Round(trained.OutputBias * ActivatedMax * outputScale);

        // From a sum to the output of the layer
        network.H1Multiplier = (float)(ActivatedMax / h1Scale);
        network.H2Multiplier = (float)(1.0 / h2Scale);
        network.H3Multiplier = (float)(1.0 / h3Scale);

        // 'checked': a network whose weights are too large for the multiplier is refused, not played wrong
        double outputMultiplier = NnueConfig.OutputScale / (ActivatedMax * outputScale) * (1 << OutputShift);
        network.OutputMultiplier = checked((int)Math.Round(outputMultiplier));

        return network;
    }

    // The largest |value|
    private static double MaxAbs(ReadOnlySpan<double> values)
    {
        double max = 0.0;
        for (int i = 0; i < values.Length; i++)
        {
            max = Math.Max(max, Math.Abs(values[i]));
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
}
