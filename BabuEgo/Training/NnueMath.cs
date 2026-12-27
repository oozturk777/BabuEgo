namespace BabuEgo;

// Forward pass, loss and gradients of the network for one position (plain loops: this is the
// reference version; a faster one must give the same numbers).
//
//   p    = sigmoid(output × OutputScale / EvalK)                      predicted win probability
//   t    = Lambda × sigmoid(score / EvalK) + (1 − Lambda) × result     target
//   loss = (p − t)²
//
// Training one position:  Forward(...)  →  Loss(forward.Output)  →  CalcGrads(...)
public static class NnueMath
{
    public static double Sigmoid(double x)
    {
        return 1.0 / (1.0 + Math.Exp(-x));
    }

    // Clipped ReLU: 0 below 0, 1 above 1
    public static double CReLU(double x)
    {
        return Math.Min(Math.Max(x, 0.0), 1.0);
    }

    // Derivative of CReLU: 1 inside 0..1, 0 outside
    public static double CReLUDerivative(double x)
    {
        if (x > 0.0 && x < 1.0)
        {
            return 1.0;
        }

        return 0.0;
    }

    public static double Target(in TrainingPosition position)
    {
        double scoreProbability = Sigmoid(position.Score / NnueConfig.EvalK);
        double result = position.Result / (double)TrainingPosition.ResultWin;
        return NnueConfig.Lambda * scoreProbability + (1.0 - NnueConfig.Lambda) * result;
    }

    // Fills forward with the layer values and the network output
    // (forward.Output × OutputScale = centipawns, side to move's view)
    public static void Forward(in NnueWeights weights, in TrainingPosition position, out NnueForward forward)
    {
        forward = new NnueForward();

        // H1: bias + one row per piece, once from white's and once from black's point of view
        for (int j = 0; j < NnueConfig.H1; j++)
        {
            forward.H1WhiteSum[j] = weights.InputBias[j];
            forward.H1BlackSum[j] = weights.InputBias[j];
        }

        for (int f = 0; f < position.FeatureCount; f++)
        {
            int whiteInput = NnueConfig.IndexFor(Color.White, position.Features[f]);
            int blackInput = NnueConfig.IndexFor(Color.Black, position.Features[f]);

            for (int j = 0; j < NnueConfig.H1; j++)
            {
                forward.H1WhiteSum[j] += weights.InputWeights[whiteInput][j];
                forward.H1BlackSum[j] += weights.InputWeights[blackInput][j];
            }

        }

        for (int j = 0; j < NnueConfig.H1; j++)
        {
            forward.H1WhiteActivated[j] = CReLU(forward.H1WhiteSum[j]);
            forward.H1BlackActivated[j] = CReLU(forward.H1BlackSum[j]);
        }

        // H2: the side to move's H1 output meets H2WeightsStm, the other side's H2WeightsNotStm; one bias.
        // References to the accumulators (no copy): white's first, swapped when black is to move.
        ref InlineArrayNnueH1<double> stmActivated = ref forward.H1WhiteActivated;
        ref InlineArrayNnueH1<double> notStmActivated = ref forward.H1BlackActivated;
        if (!position.WhiteToMove)
        {
            stmActivated = ref forward.H1BlackActivated;
            notStmActivated = ref forward.H1WhiteActivated;
        }

        for (int i = 0; i < NnueConfig.H2; i++)
        {
            double sum = weights.H2Bias[i];
            for (int j = 0; j < NnueConfig.H1; j++)
            {
                sum += weights.H2WeightsStm[i][j] * stmActivated[j];
                sum += weights.H2WeightsNotStm[i][j] * notStmActivated[j];
            }

            forward.H2Sum[i] = sum;
            forward.H2Activated[i] = CReLU(sum);
        }

        // H3
        for (int i = 0; i < NnueConfig.H3; i++)
        {
            double sum = weights.H3Bias[i];
            for (int j = 0; j < NnueConfig.H2; j++)
            {
                sum += weights.H3Weights[i][j] * forward.H2Activated[j];
            }

            forward.H3Sum[i] = sum;
            forward.H3Activated[i] = CReLU(sum);
        }

        // Output
        double output = weights.OutputBias;
        for (int j = 0; j < NnueConfig.H3; j++)
        {
            output += weights.OutputWeights[j] * forward.H3Activated[j];
        }

        forward.Output = output;
    }

    // Predicted win probability of the side to move
    public static double Probability(double output)
    {
        return Sigmoid(output * NnueConfig.OutputScale / NnueConfig.EvalK);
    }

    // Loss of one position: (p − t)²
    public static double Loss(double output, in TrainingPosition position)
    {
        double error = Probability(output) - Target(in position);
        return error * error;
    }

    // Adds the gradient of every weight and bias for one position to grad. Uses the layer values
    // Forward left in forward for the same position.
    //
    // The chain rule from the loss back to the inputs, one partial derivative per name:
    // dA_dB = dA / dB = how much A changes when B grows a little.
    //   x = H3 neuron, y = H2 neuron, j = H1 neuron
    //   Stm = side to move, NotStm = the other side
    //
    // Every layer asks its Sum the same three questions:
    //   by its bias?                       1                               -> the gradient of the bias
    //   by its weight?                     the Activated next to it        -> the gradient of the weight
    //   by the previous layer's Activated? the weight next to it           -> carried on to the previous layer
    public static void CalcGrads(in NnueWeights weights, in TrainingPosition position, in NnueForward forward,
                                 ref NnueWeights grad)
    {
        // --- Loss: Loss = Error², Error = Probability − Target, Probability = sigmoid(Output × OutputScale / EvalK)
        double probability = Probability(forward.Output);
        double error = probability - Target(in position);

        double dLoss_dError = 2.0 * error;
        const double dError_dProbability = 1.0;
        double dProbability_dOutput = probability * (1.0 - probability) * NnueConfig.OutputScale / NnueConfig.EvalK;
        double dLoss_dOutput = dLoss_dError * dError_dProbability * dProbability_dOutput;

        // --- Output = OutputBias + Σx OutputWeights[x] × H3Activated[x]
        const double dOutput_dOutputBias = 1.0;
        grad.OutputBias += dLoss_dOutput * dOutput_dOutputBias;

        for (int x = 0; x < NnueConfig.H3; x++)
        {
            double dOutput_dOutputWeights = forward.H3Activated[x];
            grad.OutputWeights[x] += dLoss_dOutput * dOutput_dOutputWeights;
        }

        // --- H3Activated[x] = CReLU(H3Sum[x]), H3Sum[x] = H3Bias[x] + Σy H3Weights[x][y] × H2Activated[y]
        // H2Activated[y] goes to every H3 neuron: its paths to the loss are summed in dLoss_dH2Activated[y]
        var dLoss_dH2Activated = new InlineArrayNnueH2<double>();

        for (int x = 0; x < NnueConfig.H3; x++)
        {
            double dOutput_dH3Activated = weights.OutputWeights[x];
            double dH3Activated_dH3Sum = CReLUDerivative(forward.H3Sum[x]);
            double dLoss_dH3Sum = dLoss_dOutput * dOutput_dH3Activated * dH3Activated_dH3Sum;
            if (dLoss_dH3Sum == 0.0)
            {
                continue;   // CReLU is flat here: every product below would be 0
            }

            const double dH3Sum_dH3Bias = 1.0;
            grad.H3Bias[x] += dLoss_dH3Sum * dH3Sum_dH3Bias;

            for (int y = 0; y < NnueConfig.H2; y++)
            {
                double dH3Sum_dH3Weights = forward.H2Activated[y];
                grad.H3Weights[x][y] += dLoss_dH3Sum * dH3Sum_dH3Weights;

                double dH3Sum_dH2Activated = weights.H3Weights[x][y];
                dLoss_dH2Activated[y] += dLoss_dH3Sum * dH3Sum_dH2Activated;
            }

        }

        // H1 is stored per color; Stm and NotStm name the same values from the side to move's view (references, no copy)
        int stmColor = Color.White;
        int notStmColor = Color.Black;
        ref readonly InlineArrayNnueH1<double> h1StmSum = ref forward.H1WhiteSum;
        ref readonly InlineArrayNnueH1<double> h1NotStmSum = ref forward.H1BlackSum;
        ref readonly InlineArrayNnueH1<double> h1StmActivated = ref forward.H1WhiteActivated;
        ref readonly InlineArrayNnueH1<double> h1NotStmActivated = ref forward.H1BlackActivated;
        if (!position.WhiteToMove)
        {
            stmColor = Color.Black;
            notStmColor = Color.White;
            h1StmSum = ref forward.H1BlackSum;
            h1NotStmSum = ref forward.H1WhiteSum;
            h1StmActivated = ref forward.H1BlackActivated;
            h1NotStmActivated = ref forward.H1WhiteActivated;
        }

        // --- H2Activated[y] = CReLU(H2Sum[y]),
        //     H2Sum[y] = H2Bias[y] + Σj H2WeightsStm[y][j] × H1StmActivated[j] + Σj H2WeightsNotStm[y][j] × H1NotStmActivated[j]
        // Every H1 value goes to every H2 neuron: its paths are summed the same way
        var dLoss_dH1StmActivated = new InlineArrayNnueH1<double>();
        var dLoss_dH1NotStmActivated = new InlineArrayNnueH1<double>();

        for (int y = 0; y < NnueConfig.H2; y++)
        {
            double dH2Activated_dH2Sum = CReLUDerivative(forward.H2Sum[y]);
            double dLoss_dH2Sum = dLoss_dH2Activated[y] * dH2Activated_dH2Sum;
            if (dLoss_dH2Sum == 0.0)
            {
                continue;
            }

            const double dH2Sum_dH2Bias = 1.0;
            grad.H2Bias[y] += dLoss_dH2Sum * dH2Sum_dH2Bias;

            for (int j = 0; j < NnueConfig.H1; j++)
            {
                double dH2Sum_dH2WeightsStm = h1StmActivated[j];
                double dH2Sum_dH2WeightsNotStm = h1NotStmActivated[j];
                grad.H2WeightsStm[y][j] += dLoss_dH2Sum * dH2Sum_dH2WeightsStm;
                grad.H2WeightsNotStm[y][j] += dLoss_dH2Sum * dH2Sum_dH2WeightsNotStm;

                double dH2Sum_dH1StmActivated = weights.H2WeightsStm[y][j];
                double dH2Sum_dH1NotStmActivated = weights.H2WeightsNotStm[y][j];
                dLoss_dH1StmActivated[j] += dLoss_dH2Sum * dH2Sum_dH1StmActivated;
                dLoss_dH1NotStmActivated[j] += dLoss_dH2Sum * dH2Sum_dH1NotStmActivated;
            }

        }

        // --- H1StmActivated[j] = CReLU(H1StmSum[j]),
        //     H1StmSum[j] = InputBias[j] + Σ InputWeights[input][j] of the pieces on the board; the same for NotStm
        // Both sides use the same InputBias and InputWeights: both shares are added to the same gradient
        var dLoss_dH1StmSum = new InlineArrayNnueH1<double>();
        var dLoss_dH1NotStmSum = new InlineArrayNnueH1<double>();

        for (int j = 0; j < NnueConfig.H1; j++)
        {
            double dH1StmActivated_dH1StmSum = CReLUDerivative(h1StmSum[j]);
            double dH1NotStmActivated_dH1NotStmSum = CReLUDerivative(h1NotStmSum[j]);
            dLoss_dH1StmSum[j] = dLoss_dH1StmActivated[j] * dH1StmActivated_dH1StmSum;
            dLoss_dH1NotStmSum[j] = dLoss_dH1NotStmActivated[j] * dH1NotStmActivated_dH1NotStmSum;

            const double dH1StmSum_dInputBias = 1.0;
            const double dH1NotStmSum_dInputBias = 1.0;
            grad.InputBias[j] += dLoss_dH1StmSum[j] * dH1StmSum_dInputBias
                                 + dLoss_dH1NotStmSum[j] * dH1NotStmSum_dInputBias;
        }

        // By a weight of the input layer: the input itself, 1 for a piece on the board and 0 for all others,
        // so only the rows of the pieces get a gradient
        for (int f = 0; f < position.FeatureCount; f++)
        {
            int stmInput = NnueConfig.IndexFor(stmColor, position.Features[f]);
            int notStmInput = NnueConfig.IndexFor(notStmColor, position.Features[f]);

            const double dH1StmSum_dInputWeights = 1.0;
            const double dH1NotStmSum_dInputWeights = 1.0;
            for (int j = 0; j < NnueConfig.H1; j++)
            {
                grad.InputWeights[stmInput][j] += dLoss_dH1StmSum[j] * dH1StmSum_dInputWeights;
                grad.InputWeights[notStmInput][j] += dLoss_dH1NotStmSum[j] * dH1NotStmSum_dInputWeights;
            }

        }

    }
}
