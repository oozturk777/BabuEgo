using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace BabuEgo;

// Vector loops over rows of numbers: double for the trainer (NnueMath), float for the engine (EvalNnue).
// SSE2 only: a 128-bit register holds 2 doubles (Vector128<double>) or 4 floats (Vector128<float>),
// so every step of a loop works on 2 or 4 numbers at once.
//   LoadVector128 / Store (movupd, movups), Add (addpd, addps), Subtract (subps), Multiply (mulpd, mulps),
//   Divide (divpd), Sqrt (sqrtpd),
//   Min (minpd, minps), Max (maxpd, maxps), MoveHighToLow (movhlps), Shuffle (shufps).
// Every x64 CPU has SSE2.
//
// The rows are as long as an NNUE layer: always a multiple of 4 numbers (SizeCheck).
public static unsafe class SIMD
{
    public const int DoublesPerVector = 2;
    public const int FloatsPerVector = 4;

    // shufps control byte: element 1 into all 4 elements (2 bits per element: 01 01 01 01)
    private const byte BroadcastElement1 = 0x55;

    // ---- double: the trainer ----

    // sum[i] += row[i]
    public static void Add(Span<double> sum, ReadOnlySpan<double> row)
    {
        fixed (double* sumPointer = sum)
        fixed (double* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += DoublesPerVector)
            {
                Vector128<double> sums = Sse2.LoadVector128(sumPointer + i);
                Vector128<double> values = Sse2.LoadVector128(rowPointer + i);

                sums = Sse2.Add(sums, values);

                Sse2.Store(sumPointer + i, sums);
            }

        }

    }

    // sum[i] += factor × row[i]
    public static void AddScaled(Span<double> sum, ReadOnlySpan<double> row, double factor)
    {
        Vector128<double> factors = Vector128.Create(factor);

        fixed (double* sumPointer = sum)
        fixed (double* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += DoublesPerVector)
            {
                Vector128<double> sums = Sse2.LoadVector128(sumPointer + i);
                Vector128<double> values = Sse2.LoadVector128(rowPointer + i);

                Vector128<double> products = Sse2.Multiply(factors, values);
                sums = Sse2.Add(sums, products);

                Sse2.Store(sumPointer + i, sums);
            }

        }

    }

    // Σ left[i] × right[i]. Two registers of partial sums: an Add has to wait for the Add before it into
    // the same register, so with two registers the CPU can work on two of them at the same time.
    // The row length must be a multiple of 4 (SizeCheck).
    public static double Dot(ReadOnlySpan<double> left, ReadOnlySpan<double> right)
    {
        Vector128<double> sums1 = Vector128<double>.Zero;   // elements 0, 1, 4, 5, ...
        Vector128<double> sums2 = Vector128<double>.Zero;   // elements 2, 3, 6, 7, ...

        fixed (double* leftPointer = left)
        fixed (double* rightPointer = right)
        {
            for (int i = 0; i < left.Length; i += 2 * DoublesPerVector)
            {
                Vector128<double> leftValues1 = Sse2.LoadVector128(leftPointer + i);
                Vector128<double> rightValues1 = Sse2.LoadVector128(rightPointer + i);
                Vector128<double> products1 = Sse2.Multiply(leftValues1, rightValues1);
                sums1 = Sse2.Add(sums1, products1);

                Vector128<double> leftValues2 = Sse2.LoadVector128(leftPointer + i + DoublesPerVector);
                Vector128<double> rightValues2 = Sse2.LoadVector128(rightPointer + i + DoublesPerVector);
                Vector128<double> products2 = Sse2.Multiply(leftValues2, rightValues2);
                sums2 = Sse2.Add(sums2, products2);
            }

        }

        Vector128<double> sums = Sse2.Add(sums1, sums2);
        return sums.GetElement(0) + sums.GetElement(1);
    }

    // activated[i] = CReLU(sum[i]) = min(max(sum[i], 0), 1)
    public static void CReLU(ReadOnlySpan<double> sum, Span<double> activated)
    {
        Vector128<double> zeros = Vector128<double>.Zero;
        Vector128<double> ones = Vector128.Create(1.0);

        fixed (double* sumPointer = sum)
        fixed (double* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += DoublesPerVector)
            {
                Vector128<double> values = Sse2.LoadVector128(sumPointer + i);

                values = Sse2.Max(values, zeros);
                values = Sse2.Min(values, ones);

                Sse2.Store(activatedPointer + i, values);
            }

        }

    }

    // ---- one instruction on a register of 2 doubles: for loops that stay outside this class (NnueAdam) ----
    // The JIT puts them in place of the call, so they cost nothing extra.

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<double> Load(double* source)
    {
        return Sse2.LoadVector128(source);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(double* target, Vector128<double> values)
    {
        Sse2.Store(target, values);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<double> Add(Vector128<double> left, Vector128<double> right)
    {
        return Sse2.Add(left, right);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<double> Subtract(Vector128<double> left, Vector128<double> right)
    {
        return Sse2.Subtract(left, right);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<double> Multiply(Vector128<double> left, Vector128<double> right)
    {
        return Sse2.Multiply(left, right);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<double> Divide(Vector128<double> left, Vector128<double> right)
    {
        return Sse2.Divide(left, right);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<double> Sqrt(Vector128<double> values)
    {
        return Sse2.Sqrt(values);
    }

    // ---- float: the engine ----

    // sum[i] += row[i]
    public static void Add(Span<float> sum, ReadOnlySpan<float> row)
    {
        fixed (float* sumPointer = sum)
        fixed (float* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += FloatsPerVector)
            {
                Vector128<float> sums = Sse2.LoadVector128(sumPointer + i);
                Vector128<float> values = Sse2.LoadVector128(rowPointer + i);

                sums = Sse2.Add(sums, values);

                Sse2.Store(sumPointer + i, sums);
            }

        }

    }

    // sum[i] -= row[i]
    public static void Subtract(Span<float> sum, ReadOnlySpan<float> row)
    {
        fixed (float* sumPointer = sum)
        fixed (float* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += FloatsPerVector)
            {
                Vector128<float> sums = Sse2.LoadVector128(sumPointer + i);
                Vector128<float> values = Sse2.LoadVector128(rowPointer + i);

                sums = Sse2.Subtract(sums, values);

                Sse2.Store(sumPointer + i, sums);
            }

        }

    }

    // Σ left[i] × right[i]: 4 products at a time added into 4 partial sums, added up at the end.
    // (Sse41.DotProduct, dpps, does a 4-float dot product in one instruction, but measured 2× slower here.)
    public static float Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        Vector128<float> sums = Vector128<float>.Zero;

        fixed (float* leftPointer = left)
        fixed (float* rightPointer = right)
        {
            for (int i = 0; i < left.Length; i += FloatsPerVector)
            {
                Vector128<float> leftValues = Sse2.LoadVector128(leftPointer + i);
                Vector128<float> rightValues = Sse2.LoadVector128(rightPointer + i);

                Vector128<float> products = Sse2.Multiply(leftValues, rightValues);
                sums = Sse2.Add(sums, products);
            }

        }

        // sums = (s0, s1, s2, s3)
        Vector128<float> highHalf = Sse2.MoveHighToLow(sums, sums);                // (s2, s3, ...)
        sums = Sse2.Add(sums, highHalf);                                           // (s0+s2, s1+s3, ...)
        Vector128<float> element1 = Sse2.Shuffle(sums, sums, BroadcastElement1);   // (s1+s3, ...)
        sums = Sse2.AddScalar(sums, element1);                                     // (s0+s2+s1+s3, ...)
        return sums.ToScalar();
    }

    // activated[i] = CReLU(sum[i]) = min(max(sum[i], 0), 1)
    public static void CReLU(ReadOnlySpan<float> sum, Span<float> activated)
    {
        Vector128<float> zeros = Vector128<float>.Zero;
        Vector128<float> ones = Vector128.Create(1.0f);

        fixed (float* sumPointer = sum)
        fixed (float* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += FloatsPerVector)
            {
                Vector128<float> values = Sse2.LoadVector128(sumPointer + i);

                values = Sse2.Max(values, zeros);
                values = Sse2.Min(values, ones);

                Sse2.Store(activatedPointer + i, values);
            }

        }

    }
}
