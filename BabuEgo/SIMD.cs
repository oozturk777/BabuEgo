using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace BabuEgo;

// Vector loops over rows of numbers: double for the trainer (NnueMath, NnueAdam), int16 / int8 for the
// engine (EvalNnue). The only class that knows registers and instruction sets.
//
// Vector<T> is as wide as the CPU allows; the program finds out when it starts:
//                    double   int32   int16   int8
//   SSE  (128 bit)      2       4       8      16
//   AVX2 (256 bit)      4       8      16      32
//
// Vector<T> has no method for two instructions that the engine needs. They are at the end of this class,
// with one branch for AVX2 and one for SSE. The JIT knows the CPU and removes the other branch.
//
// Rows are as long as an NNUE layer: always a multiple of RowUnit numbers (SizeCheck). An int8 row that is
// not a multiple of an AVX2 register (16, 48, ...) is multiplied with SSE registers: DotSse.
public static unsafe class SIMD
{
    public const int RowUnit = 16;   // 16 int8 fill one SSE register

    private const int SseBytes = 16;

    public static int DoublesPerVector => Vector<double>.Count;

    // ---- double: the trainer ----

    // sum[i] += row[i]
    public static void Add(Span<double> sum, ReadOnlySpan<double> row)
    {
        fixed (double* sumPointer = sum)
        fixed (double* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += Vector<double>.Count)
            {
                Vector<double> sums = Vector.Load(sumPointer + i);
                Vector<double> values = Vector.Load(rowPointer + i);

                sums = Vector.Add(sums, values);

                Vector.Store(sums, sumPointer + i);
            }

        }

    }

    // sum[i] += factor × row[i]
    public static void AddScaled(Span<double> sum, ReadOnlySpan<double> row, double factor)
    {
        var factors = new Vector<double>(factor);

        fixed (double* sumPointer = sum)
        fixed (double* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += Vector<double>.Count)
            {
                Vector<double> sums = Vector.Load(sumPointer + i);
                Vector<double> values = Vector.Load(rowPointer + i);

                Vector<double> products = Vector.Multiply(factors, values);
                sums = Vector.Add(sums, products);

                Vector.Store(sums, sumPointer + i);
            }

        }

    }

    // Σ left[i] × right[i]. The numbers are added in another order with AVX2 than with SSE, so the last
    // digits can differ.
    public static double Dot(ReadOnlySpan<double> left, ReadOnlySpan<double> right)
    {
        Vector<double> sums = Vector<double>.Zero;

        fixed (double* leftPointer = left)
        fixed (double* rightPointer = right)
        {
            for (int i = 0; i < left.Length; i += Vector<double>.Count)
            {
                Vector<double> leftValues = Vector.Load(leftPointer + i);
                Vector<double> rightValues = Vector.Load(rightPointer + i);

                Vector<double> products = Vector.Multiply(leftValues, rightValues);
                sums = Vector.Add(sums, products);
            }

        }

        return Vector.Sum(sums);
    }

    // activated[i] = CReLU(sum[i]) = min(max(sum[i], 0), 1)
    public static void CReLU(ReadOnlySpan<double> sum, Span<double> activated)
    {
        Vector<double> zeros = Vector<double>.Zero;
        Vector<double> ones = Vector<double>.One;

        fixed (double* sumPointer = sum)
        fixed (double* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += Vector<double>.Count)
            {
                Vector<double> values = Vector.Load(sumPointer + i);

                values = Vector.Max(values, zeros);
                values = Vector.Min(values, ones);

                Vector.Store(values, activatedPointer + i);
            }

        }

    }

    // ---- int16 / int8: the engine ----

    // sum[i] += row[i]
    public static void Add(Span<short> sum, ReadOnlySpan<short> row)
    {
        fixed (short* sumPointer = sum)
        fixed (short* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += Vector<short>.Count)
            {
                Vector<short> sums = Vector.Load(sumPointer + i);
                Vector<short> values = Vector.Load(rowPointer + i);

                sums = Vector.Add(sums, values);

                Vector.Store(sums, sumPointer + i);
            }

        }

    }

    // sum[i] -= row[i]
    public static void Subtract(Span<short> sum, ReadOnlySpan<short> row)
    {
        fixed (short* sumPointer = sum)
        fixed (short* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += Vector<short>.Count)
            {
                Vector<short> sums = Vector.Load(sumPointer + i);
                Vector<short> values = Vector.Load(rowPointer + i);

                sums = Vector.Subtract(sums, values);

                Vector.Store(sums, sumPointer + i);
            }

        }

    }

    // activated[i] = sum[i] × multiplier, limited to 0 ... 127 and rounded (H1: multiplier = 127 / scale)
    public static void CReLU(ReadOnlySpan<short> sum, Span<byte> activated, float multiplier)
    {
        fixed (short* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += Vector<short>.Count)
            {
                Vector<short> shorts = Vector.Load(sumPointer + i);

                // One register of int16 to two of int32
                Vector.Widen(shorts, out Vector<int> sums1, out Vector<int> sums2);

                StoreCReLU(sums1, multiplier, activatedPointer + i);
                StoreCReLU(sums2, multiplier, activatedPointer + i + Vector<int>.Count);
            }

        }

    }

    // The same for int32 sums (H2, H3: multiplier = 1 / scale)
    public static void CReLU(ReadOnlySpan<int> sum, Span<byte> activated, float multiplier)
    {
        fixed (int* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += Vector<int>.Count)
            {
                Vector<int> sums = Vector.Load(sumPointer + i);

                StoreCReLU(sums, multiplier, activatedPointer + i);
            }

        }

    }

    // One register of sums to its outputs: sum × multiplier, limited to 0 ... 127, rounded, stored as int8
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreCReLU(Vector<int> sums, float multiplier, byte* activated)
    {
        Vector<float> values = Vector.ConvertToSingle(sums);

        values = Vector.Multiply(values, new Vector<float>(multiplier));
        values = Vector.Max(values, Vector<float>.Zero);
        values = Vector.Min(values, new Vector<float>(Network.ActivatedMax));
        values = Vector.Add(values, new Vector<float>(0.5f));       // rounds: the conversion to int drops the fraction

        Vector<int> ints = Vector.ConvertToInt32(values);
        Vector<short> shorts = Vector.Narrow(ints, ints);
        Vector<sbyte> bytes = Vector.Narrow(shorts, shorts);        // the outputs are the first quarter

        if (Vector<int>.Count == 8)
        {
            *(ulong*)activated = Vector.AsVectorUInt64(bytes)[0];   // AVX2: 8 outputs
        }
        else
        {
            *(uint*)activated = Vector.AsVectorUInt32(bytes)[0];    // SSE: 4 outputs
        }

    }

    // Σ left[i] × right[i], left 0 ... 127.
    // MultiplyAddAdjacent adds two products into an int16: at most 2 × 127 × 127 = 32258, so it never overflows.
    public static int Dot(ReadOnlySpan<byte> left, ReadOnlySpan<sbyte> right)
    {
        if (left.Length % Vector<byte>.Count != 0)
        {
            return DotSse(left, right);
        }

        Vector<short> ones = Vector<short>.One;
        Vector<int> sums = Vector<int>.Zero;

        fixed (byte* leftPointer = left)
        fixed (sbyte* rightPointer = right)
        {
            for (int i = 0; i < left.Length; i += Vector<byte>.Count)
            {
                Vector<byte> leftValues = Vector.Load(leftPointer + i);
                Vector<sbyte> rightValues = Vector.Load(rightPointer + i);

                Vector<short> pairs = MultiplyAddAdjacent(leftValues, rightValues);   // two int8 products per int16
                Vector<int> fours = MultiplyAddAdjacent(pairs, ones);                 // two int16 per int32
                sums = Vector.Add(sums, fours);
            }

        }

        return Vector.Sum(sums);
    }

    // For rows that do not fill AVX2 registers
    private static int DotSse(ReadOnlySpan<byte> left, ReadOnlySpan<sbyte> right)
    {
        Vector128<short> ones = Vector128<short>.One;
        Vector128<int> sums = Vector128<int>.Zero;

        fixed (byte* leftPointer = left)
        fixed (sbyte* rightPointer = right)
        {
            for (int i = 0; i < left.Length; i += SseBytes)
            {
                Vector128<byte> leftValues = Sse2.LoadVector128(leftPointer + i);
                Vector128<sbyte> rightValues = Sse2.LoadVector128(rightPointer + i);

                Vector128<short> pairs = Ssse3.MultiplyAddAdjacent(leftValues, rightValues);
                Vector128<int> fours = Sse2.MultiplyAddAdjacent(pairs, ones);
                sums = Sse2.Add(sums, fours);
            }

        }

        return Vector128.Sum(sums);
    }

    // ---- instructions that Vector<T> does not have: one branch for AVX2, one for SSE ----
    // Vector<T> is 256 bits wide exactly when the CPU has AVX2. AsVector256 / AsVector128 / AsVector only
    // change the type, they cost nothing.

    // left[2i] × right[2i] + left[2i + 1] × right[2i + 1], two int8 products per int16
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<short> MultiplyAddAdjacent(Vector<byte> left, Vector<sbyte> right)
    {
        if (Avx2.IsSupported)
        {
            Vector256<short> wide = Avx2.MultiplyAddAdjacent(left.AsVector256(), right.AsVector256());
            return wide.AsVector();
        }

        Vector128<short> narrow = Ssse3.MultiplyAddAdjacent(left.AsVector128(), right.AsVector128());
        return narrow.AsVector();
    }

    // The same with int16 products, two per int32
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<int> MultiplyAddAdjacent(Vector<short> left, Vector<short> right)
    {
        if (Avx2.IsSupported)
        {
            Vector256<int> wide = Avx2.MultiplyAddAdjacent(left.AsVector256(), right.AsVector256());
            return wide.AsVector();
        }

        Vector128<int> narrow = Sse2.MultiplyAddAdjacent(left.AsVector128(), right.AsVector128());
        return narrow.AsVector();
    }
}
