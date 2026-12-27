namespace BabuEgo;

// Checks NnueMath.CalcGrads against numerical derivatives (UCI command "nnuegradcheck <file> [positions]").
//
// For a few random weights of every parameter group:
//   analytic  = the gradient from NnueMath.CalcGrads, summed over the positions,
//   numerical = (L(w + eps) − L(w − eps)) / (2 eps), L = loss summed over the positions.
// Near a CReLU corner (input exactly 0 or 1) the numerical derivative is not defined: if two step
// sizes give different numerical values, the sample is skipped and counted as "corner".
public static class NnueGradCheck
{
    public const int DefaultPositions = 16;
    private const int NetworkSeed = 1;
    private const int SampleSeed = 2;
    private const int SamplesPerGroup = 20;
    private const double Epsilon = 1e-5;
    private const double SmallEpsilon = 1e-6;
    private const double CornerTolerance = 1e-4;    // relative difference of the two numerical values
    private const double PassTolerance = 1e-5;      // relative difference analytic / numerical
    private const double TinyGradient = 1e-10;      // below this both values count as 0

    // The fields of NnueWeights in their order
    private static readonly (string Name, int Rows, int Columns)[] Groups =
    {
        ("InputWeights", NnueConfig.Inputs, NnueConfig.H1),
        ("InputBias", 1, NnueConfig.H1),
        ("H2WeightsStm", NnueConfig.H2, NnueConfig.H1),
        ("H2WeightsNotStm", NnueConfig.H2, NnueConfig.H1),
        ("H2Bias", 1, NnueConfig.H2),
        ("H3Weights", NnueConfig.H3, NnueConfig.H2),
        ("H3Bias", 1, NnueConfig.H3),
        ("OutputWeights", 1, NnueConfig.H3),
        ("OutputBias", 1, 1)
    };

    // Static: too big for the stack (see NnueWeights)
    private static NnueWeights weights;
    private static NnueWeights grad;

    public static void Run(string path, int positionCount, Action<string> output)
    {
        if (!File.Exists(path))
        {
            output($"info string nnuegradcheck missing file {path}");
            return;
        }

        var positions = new List<TrainingPosition>();
        foreach (string line in File.ReadLines(path))
        {
            if (positions.Count >= positionCount)
            {
                break;
            }

            if (TrainingData.TryParseLine(line, out TrainingPosition position))
            {
                positions.Add(position);
            }

        }

        weights.Randomize(NetworkSeed);
        grad.Clear();

        // Analytic gradients: the same steps as the trainer
        foreach (TrainingPosition position in positions)
        {
            NnueMath.Forward(in weights, in position, out NnueForward forward);
            NnueMath.CalcGrads(in weights, in position, in forward, ref grad);
        }

        double totalLoss = TotalLoss(in weights, positions);
        output($"info string nnuegradcheck positions {positions.Count} loss {totalLoss:E6}");

        var random = new Random(SampleSeed);
        bool allPassed = true;
        int first = 0;   // index of the group's first number in Values()

        foreach ((string name, int rows, int columns) in Groups)
        {
            double maxError = 0.0;
            int checkedCount = 0;
            int corners = 0;

            for (int s = 0; s < SamplesPerGroup; s++)
            {
                int row = PickRow(name, rows, positions, random);
                int column = random.Next(columns);
                int index = first + row * columns + column;

                double analytic = grad.Values()[index];
                double numerical = Numerical(ref weights, index, Epsilon, positions);
                double numericalSmall = Numerical(ref weights, index, SmallEpsilon, positions);

                if (RelativeDifference(numerical, numericalSmall) > CornerTolerance)
                {
                    corners++;
                    continue;
                }

                checkedCount++;
                maxError = Math.Max(maxError, RelativeDifference(analytic, numerical));
            }

            first += rows * columns;

            bool passed = maxError < PassTolerance;
            if (!passed)
            {
                allPassed = false;
            }

            output($"info string nnuegradcheck {name,-16} checked {checkedCount,2} corner {corners,2} max relative error {maxError:E2} {(passed ? "ok" : "FAIL")}");
        }

        output($"info string nnuegradcheck {(allPassed ? "PASSED" : "FAILED")}");
    }

    // Input rows: only the rows of pieces on the board have a gradient, so pick one of those
    private static int PickRow(string name, int rowCount, List<TrainingPosition> positions, Random random)
    {
        if (name != "InputWeights")
        {
            return random.Next(rowCount);
        }

        TrainingPosition position = positions[random.Next(positions.Count)];
        int feature = position.Features[random.Next(position.FeatureCount)];
        int perspective = random.Next(Color.Count);
        return NnueConfig.IndexFor(perspective, feature);
    }

    private static double Numerical(ref NnueWeights weights, int index, double epsilon,
                                    List<TrainingPosition> positions)
    {
        Span<double> values = weights.Values();
        double saved = values[index];

        values[index] = saved + epsilon;
        double lossPlus = TotalLoss(in weights, positions);

        values[index] = saved - epsilon;
        double lossMinus = TotalLoss(in weights, positions);

        values[index] = saved;
        return (lossPlus - lossMinus) / (2.0 * epsilon);
    }

    private static double TotalLoss(in NnueWeights weights, List<TrainingPosition> positions)
    {
        double loss = 0.0;
        foreach (TrainingPosition position in positions)
        {
            NnueMath.Forward(in weights, in position, out NnueForward forward);
            loss += NnueMath.Loss(forward.Output, in position);
        }

        return loss;
    }

    private static double RelativeDifference(double a, double b)
    {
        double scale = Math.Max(Math.Abs(a), Math.Abs(b));
        if (scale < TinyGradient)
        {
            return 0.0;
        }

        return Math.Abs(a - b) / scale;
    }
}
