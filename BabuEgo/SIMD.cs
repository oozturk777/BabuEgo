using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace BabuEgo;

// Vector loops over rows of doubles, for the trainer (NnueMath). SSE2 only: a 128-bit register
// (Vector128<double>) holds 2 doubles, so every step of a loop works on 2 numbers at once.
//   LoadVector128 / Store (movupd), Add (addpd), Multiply (mulpd), Min (minpd), Max (maxpd).
// Every x64 CPU has SSE2.
//
// The rows are as long as an NNUE layer: always an even number of doubles (SizeCheck).
public static unsafe class SIMD
{
    public const int DoublesPerVector = 2;

    // sum[i] += row[i]
    public static void Add(Span<double> sum, ReadOnlySpan<double> row)
    {
        fixed (double* sumPointer = sum)
        fixed (double* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += DoublesPerVector)
            {
                Sse2.Store(sumPointer + i, Sse2.Add(Sse2.LoadVector128(sumPointer + i), Sse2.LoadVector128(rowPointer + i)));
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
                Vector128<double> product = Sse2.Multiply(factors, Sse2.LoadVector128(rowPointer + i));
                Sse2.Store(sumPointer + i, Sse2.Add(Sse2.LoadVector128(sumPointer + i), product));
            }

        }

    }

    // Σ left[i] × right[i]: 2 products at a time added into 2 partial sums, added up at the end
    public static double Dot(ReadOnlySpan<double> left, ReadOnlySpan<double> right)
    {
        Vector128<double> sum = Vector128<double>.Zero;

        fixed (double* leftPointer = left)
        fixed (double* rightPointer = right)
        {
            for (int i = 0; i < left.Length; i += DoublesPerVector)
            {
                sum = Sse2.Add(sum, Sse2.Multiply(Sse2.LoadVector128(leftPointer + i), Sse2.LoadVector128(rightPointer + i)));
            }

        }

        return sum.GetElement(0) + sum.GetElement(1);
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
                Sse2.Store(activatedPointer + i, Sse2.Min(Sse2.Max(Sse2.LoadVector128(sumPointer + i), zeros), ones));
            }

        }

    }
}
