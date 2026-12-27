namespace BabuEgo;

// Adam optimizer. The weights, their gradients, M and V are all NnueWeights: for every
// weight they have the same name and place.
//
//   g = gradient / batch size
//   M = Beta1 × M + (1 − Beta1) × g
//   V = Beta2 × V + (1 − Beta2) × g²
//   w = w − lr × (M / (1 − Beta1^t)) / (sqrt(V / (1 − Beta2^t)) + Epsilon)
public sealed class NnueAdam
{
    private const double Beta1 = 0.9;
    private const double Beta2 = 0.999;
    private const double Epsilon = 1e-8;

    private NnueWeights m;   // not readonly: Values() would work on a copy
    private NnueWeights v;
    private long steps;

    public void Step(ref NnueWeights weights, in NnueWeights grad, int batchSize, double learningRate)
    {
        steps++;
        double correction1 = 1.0 - Math.Pow(Beta1, steps);
        double correction2 = 1.0 - Math.Pow(Beta2, steps);

        // Every weight, its gradient, M and V have the same index i
        Span<double> weightValues = weights.Values();
        ReadOnlySpan<double> gradValues = grad.ReadValues();
        Span<double> mValues = m.Values();
        Span<double> vValues = v.Values();

        for (int i = 0; i < weightValues.Length; i++)
        {
            double g = gradValues[i] / batchSize;
            mValues[i] = Beta1 * mValues[i] + (1.0 - Beta1) * g;
            vValues[i] = Beta2 * vValues[i] + (1.0 - Beta2) * g * g;

            double mHat = mValues[i] / correction1;
            double vHat = vValues[i] / correction2;
            weightValues[i] -= learningRate * mHat / (Math.Sqrt(vHat) + Epsilon);
        }

        weights.ClipHiddenWeights(NnueConfig.HiddenWeightLimit);
    }
}
