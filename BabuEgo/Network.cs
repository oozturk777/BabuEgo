using System.Reflection;
using System.Runtime.InteropServices;

namespace BabuEgo;

// The network's weights as the engine uses them (EvalNnue): float.
// The trainer has the same weights as double (NnueWeights); Load reads its file and converts them.
public sealed class Network
{
    public float[][] InputWeights = Array.Empty<float[]>();
    public float[] InputBias = Array.Empty<float>();
    public float[][] H2WeightsStm = Array.Empty<float[]>();
    public float[][] H2WeightsNotStm = Array.Empty<float[]>();
    public float[] H2Bias = Array.Empty<float>();
    public float[][] H3Weights = Array.Empty<float[]>();
    public float[] H3Bias = Array.Empty<float>();
    public float[] OutputWeights = Array.Empty<float>();
    public float OutputBias;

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

    // The doubles just read, as float
    private static Network FromTrained()
    {
        return new Network
        {
            InputWeights = RowsToFloat<InlineArrayNnueH1<double>>(trained.InputWeights),
            InputBias = ToFloat(trained.InputBias),
            H2WeightsStm = RowsToFloat<InlineArrayNnueH1<double>>(trained.H2WeightsStm),
            H2WeightsNotStm = RowsToFloat<InlineArrayNnueH1<double>>(trained.H2WeightsNotStm),
            H2Bias = ToFloat(trained.H2Bias),
            H3Weights = RowsToFloat<InlineArrayNnueH2<double>>(trained.H3Weights),
            H3Bias = ToFloat(trained.H3Bias),
            OutputWeights = ToFloat(trained.OutputWeights),
            OutputBias = (float)trained.OutputBias
        };
    }

    private static float[] ToFloat(ReadOnlySpan<double> values)
    {
        var result = new float[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            result[i] = (float)values[i];
        }

        return result;
    }

    // A matrix: every row (TRow, a struct of doubles) to a float array
    private static float[][] RowsToFloat<TRow>(ReadOnlySpan<TRow> rows) where TRow : struct
    {
        var result = new float[rows.Length][];
        for (int i = 0; i < rows.Length; i++)
        {
            result[i] = ToFloat(MemoryMarshal.Cast<TRow, double>(rows.Slice(i, 1)));
        }

        return result;
    }
}
