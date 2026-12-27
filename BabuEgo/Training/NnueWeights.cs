namespace BabuEgo;

// One number for every weight and bias of the network. The same type holds the weights themselves,
// their gradients (summed over a batch) and Adam's M and V, so every weight, its gradient, M and V
// have the same name and place. The engine loads the weights from the network file (NnueEval).
//
//   input (768, sparse) --InputWeights--> H1 (two accumulators: side to move, other side)
//   H1 stm --H2WeightsStm--+
//                          +--> H2 --H3Weights--> H3 --OutputWeights--> output
//   H1 notStm --H2WeightsNotStm--+
//
// A struct of references to arrays: a copy shares the arrays, it does not duplicate the numbers.
// Always create it with new NnueWeights(): default(NnueWeights) has no arrays.
// Passed with "in" where it is only read, with "ref" where its numbers change.
//
// Matrices are stored as rows: Weights[to][from]; InputWeights[input][H1] (one row per input,
// so an active input adds one row to the accumulator).
public readonly struct NnueWeights
{
    public readonly double[][] InputWeights = NewMatrix(NnueConfig.Inputs, NnueConfig.H1);
    public readonly double[] InputBias = new double[NnueConfig.H1];

    public readonly double[][] H2WeightsStm = NewMatrix(NnueConfig.H2, NnueConfig.H1);
    public readonly double[][] H2WeightsNotStm = NewMatrix(NnueConfig.H2, NnueConfig.H1);
    public readonly double[] H2Bias = new double[NnueConfig.H2];

    public readonly double[][] H3Weights = NewMatrix(NnueConfig.H3, NnueConfig.H2);
    public readonly double[] H3Bias = new double[NnueConfig.H3];

    public readonly double[] OutputWeights = new double[NnueConfig.H3];
    public readonly double[] OutputBias = new double[1];   // one value; an array so every parameter is in a row

    // All numbers 0 (the field initializers above create the arrays)
    public NnueWeights()
    {
    }

    // Every parameter as named groups of rows (same order in every instance)
    public IEnumerable<(string Name, double[][] Rows)> Groups()
    {
        yield return ("InputWeights", InputWeights);
        yield return ("InputBias", new[] { InputBias });
        yield return ("H2WeightsStm", H2WeightsStm);
        yield return ("H2WeightsNotStm", H2WeightsNotStm);
        yield return ("H2Bias", new[] { H2Bias });
        yield return ("H3Weights", H3Weights);
        yield return ("H3Bias", new[] { H3Bias });
        yield return ("OutputWeights", new[] { OutputWeights });
        yield return ("OutputBias", new[] { OutputBias });
    }

    // All values to 0 (used for the gradients before every batch)
    public void Clear()
    {
        foreach ((string _, double[][] rows) in Groups())
        {
            foreach (double[] row in rows)
            {
                Array.Clear(row);
            }

        }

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

        Fill(InputWeights, random, inputLimit);
        Fill(H2WeightsStm, random, h2Limit);
        Fill(H2WeightsNotStm, random, h2Limit);
        Fill(H3Weights, random, h3Limit);
        Fill(new[] { OutputWeights }, random, outputLimit);

        Array.Clear(InputBias);
        Array.Clear(H2Bias);
        Array.Clear(H3Bias);
        Array.Clear(OutputBias);
    }

    // Keeps the weights that become int8 in the engine (H2, H3, output) inside ±limit
    public void ClipHiddenWeights(double limit)
    {
        Clip(H2WeightsStm, limit);
        Clip(H2WeightsNotStm, limit);
        Clip(H3Weights, limit);
        Clip(new[] { OutputWeights }, limit);
    }

    private static void Clip(double[][] rows, double limit)
    {
        foreach (double[] row in rows)
        {
            for (int i = 0; i < row.Length; i++)
            {
                row[i] = Math.Clamp(row[i], -limit, limit);
            }

        }

    }

    private static void Fill(double[][] rows, Random random, double limit)
    {
        foreach (double[] row in rows)
        {
            for (int i = 0; i < row.Length; i++)
            {
                row[i] = (random.NextDouble() * 2.0 - 1.0) * limit;
            }

        }

    }

    private static double[][] NewMatrix(int rows, int columns)
    {
        var matrix = new double[rows][];
        for (int i = 0; i < rows; i++)
        {
            matrix[i] = new double[columns];
        }

        return matrix;
    }
}
