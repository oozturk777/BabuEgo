using System.Numerics;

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

        // 2 weights at a time, with AVX2 4 (the same formulas as below)
        int vectorized = weightValues.Length / SIMD.DoublesPerVector * SIMD.DoublesPerVector;
        StepVectors(weightValues, gradValues, mValues, vValues, vectorized, batchSize, learningRate, correction1, correction2);

        // The last ones alone, if any are left
        for (int i = vectorized; i < weightValues.Length; i++)
        {
            double g = gradValues[i] / batchSize;
            mValues[i] = Beta1 * mValues[i] + (1.0 - Beta1) * g;
            vValues[i] = Beta2 * vValues[i] + (1.0 - Beta2) * g * g;

            double mHat = mValues[i] / correction1;
            double vHat = vValues[i] / correction2;
            weightValues[i] -= learningRate * mHat / (Math.Sqrt(vHat) + Epsilon);
        }

        weights.ClipInputWeights(NnueConfig.InputWeightLimit, NnueConfig.InputBiasLimit);
        weights.ClipHiddenWeights(NnueConfig.HiddenWeightLimit);
    }

    private static unsafe void StepVectors(Span<double> weightValues, ReadOnlySpan<double> gradValues,
                                           Span<double> mValues, Span<double> vValues, int count,
                                           int batchSize, double learningRate, double correction1, double correction2)
    {
        var beta1 = new Vector<double>(Beta1);
        var beta2 = new Vector<double>(Beta2);
        var oneMinusBeta1 = new Vector<double>(1.0 - Beta1);
        var oneMinusBeta2 = new Vector<double>(1.0 - Beta2);
        var epsilon = new Vector<double>(Epsilon);
        var batchSizes = new Vector<double>(batchSize);
        var learningRates = new Vector<double>(learningRate);
        var corrections1 = new Vector<double>(correction1);
        var corrections2 = new Vector<double>(correction2);

        fixed (double* weightPointer = weightValues)
        fixed (double* gradPointer = gradValues)
        fixed (double* mPointer = mValues)
        fixed (double* vPointer = vValues)
        {
            for (int i = 0; i < count; i += SIMD.DoublesPerVector)
            {
                Vector<double> w = Vector.Load(weightPointer + i);
                Vector<double> g = Vector.Load(gradPointer + i);
                Vector<double> mOld = Vector.Load(mPointer + i);
                Vector<double> vOld = Vector.Load(vPointer + i);

                // g = gradient / batch size
                g = Vector.Divide(g, batchSizes);

                // M = Beta1 × M + (1 − Beta1) × g
                Vector<double> mKept = Vector.Multiply(beta1, mOld);
                Vector<double> mAdded = Vector.Multiply(oneMinusBeta1, g);
                Vector<double> mNew = Vector.Add(mKept, mAdded);
                Vector.Store(mNew, mPointer + i);

                // V = Beta2 × V + (1 − Beta2) × g²
                Vector<double> vKept = Vector.Multiply(beta2, vOld);
                Vector<double> vAdded = Vector.Multiply(oneMinusBeta2, g);
                vAdded = Vector.Multiply(vAdded, g);
                Vector<double> vNew = Vector.Add(vKept, vAdded);
                Vector.Store(vNew, vPointer + i);

                // w = w − lr × mHat / (sqrt(vHat) + Epsilon)
                Vector<double> mHat = Vector.Divide(mNew, corrections1);
                Vector<double> vHat = Vector.Divide(vNew, corrections2);
                Vector<double> numerator = Vector.Multiply(learningRates, mHat);
                Vector<double> denominator = Vector.SquareRoot(vHat);
                denominator = Vector.Add(denominator, epsilon);
                Vector<double> change = Vector.Divide(numerator, denominator);
                w = Vector.Subtract(w, change);
                Vector.Store(w, weightPointer + i);
            }

        }

    }
}
