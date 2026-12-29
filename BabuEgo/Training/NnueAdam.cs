using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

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

        // 2 weights at a time (SSE2, the same formulas as below)
        int vectorized = weightValues.Length / SIMD.DoublesPerVector * SIMD.DoublesPerVector;
        StepVectors(weightValues, gradValues, mValues, vValues, vectorized, batchSize, learningRate, correction1, correction2);

        // The last one alone if their number is odd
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
        Vector128<double> beta1 = Vector128.Create(Beta1);
        Vector128<double> beta2 = Vector128.Create(Beta2);
        Vector128<double> oneMinusBeta1 = Vector128.Create(1.0 - Beta1);
        Vector128<double> oneMinusBeta2 = Vector128.Create(1.0 - Beta2);
        Vector128<double> epsilon = Vector128.Create(Epsilon);
        Vector128<double> batchSizes = Vector128.Create((double)batchSize);
        Vector128<double> learningRates = Vector128.Create(learningRate);
        Vector128<double> corrections1 = Vector128.Create(correction1);
        Vector128<double> corrections2 = Vector128.Create(correction2);

        fixed (double* weightPointer = weightValues)
        fixed (double* gradPointer = gradValues)
        fixed (double* mPointer = mValues)
        fixed (double* vPointer = vValues)
        {
            for (int i = 0; i < count; i += SIMD.DoublesPerVector)
            {
                Vector128<double> w = Sse2.LoadVector128(weightPointer + i);
                Vector128<double> g = Sse2.LoadVector128(gradPointer + i);
                Vector128<double> mOld = Sse2.LoadVector128(mPointer + i);
                Vector128<double> vOld = Sse2.LoadVector128(vPointer + i);

                // g = gradient / batch size
                g = Sse2.Divide(g, batchSizes);

                // M = Beta1 × M + (1 − Beta1) × g
                Vector128<double> mKept = Sse2.Multiply(beta1, mOld);
                Vector128<double> mAdded = Sse2.Multiply(oneMinusBeta1, g);
                Vector128<double> mNew = Sse2.Add(mKept, mAdded);
                Sse2.Store(mPointer + i, mNew);

                // V = Beta2 × V + (1 − Beta2) × g²
                Vector128<double> vKept = Sse2.Multiply(beta2, vOld);
                Vector128<double> vAdded = Sse2.Multiply(oneMinusBeta2, g);
                vAdded = Sse2.Multiply(vAdded, g);
                Vector128<double> vNew = Sse2.Add(vKept, vAdded);
                Sse2.Store(vPointer + i, vNew);

                // w = w − lr × mHat / (sqrt(vHat) + Epsilon)
                Vector128<double> mHat = Sse2.Divide(mNew, corrections1);
                Vector128<double> vHat = Sse2.Divide(vNew, corrections2);
                Vector128<double> numerator = Sse2.Multiply(learningRates, mHat);
                Vector128<double> denominator = Sse2.Sqrt(vHat);
                denominator = Sse2.Add(denominator, epsilon);
                Vector128<double> change = Sse2.Divide(numerator, denominator);
                w = Sse2.Subtract(w, change);
                Sse2.Store(weightPointer + i, w);
            }

        }

    }
}
