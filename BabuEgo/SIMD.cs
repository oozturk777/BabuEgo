using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace BabuEgo;

// Vector loops over rows of doubles, for the trainer (NnueMath). SSE2 only: a 128-bit register
// (Vector128<double>) holds 2 doubles, so every step of a loop works on 2 numbers at once.
//   LoadVector128 / Store (movupd), Add (addpd), Multiply (mulpd), Min (minpd), Max (maxpd).
// Every x64 CPU has SSE2.
//
// The rows are as long as an NNUE layer: always a multiple of 4 doubles (SizeCheck).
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
}
