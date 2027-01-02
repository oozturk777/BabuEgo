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
// Vector<T> has no method for four instructions that the engine needs. They are at the end of this class,
// with one branch for AVX2 and one for SSE. The JIT knows the CPU and removes the other branch.
//
// Rows are as long as an NNUE layer: always a multiple of RowUnit numbers (SizeCheck). An int8 row that is
// not a multiple of an AVX2 register (16, 48, ...) is done with SSE registers: methods ending in Sse.
public static unsafe class SIMD
{
    public const int RowUnit = 16;   // 16 int8 fill one SSE register

    private const int SseInts = 4;
    private const int SseShorts = 8;
    private const int SseBytes = 16;

    // vpermq control byte: 64-bit blocks (0, 2, 1, 3)
    private const byte SwapMiddleBlocks = 0xD8;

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

    // Σ left[i] × right[i]. Two registers of partial sums: an Add has to wait for the Add before it into
    // the same register, so with two registers the CPU can work on two of them at the same time.
    // The numbers are added in another order with AVX2 than with SSE, so the last digits can differ.
    public static double Dot(ReadOnlySpan<double> left, ReadOnlySpan<double> right)
    {
        Vector<double> sums1 = Vector<double>.Zero;
        Vector<double> sums2 = Vector<double>.Zero;

        fixed (double* leftPointer = left)
        fixed (double* rightPointer = right)
        {
            for (int i = 0; i < left.Length; i += 2 * Vector<double>.Count)
            {
                Vector<double> leftValues1 = Vector.Load(leftPointer + i);
                Vector<double> rightValues1 = Vector.Load(rightPointer + i);
                Vector<double> products1 = Vector.Multiply(leftValues1, rightValues1);
                sums1 = Vector.Add(sums1, products1);

                Vector<double> leftValues2 = Vector.Load(leftPointer + i + Vector<double>.Count);
                Vector<double> rightValues2 = Vector.Load(rightPointer + i + Vector<double>.Count);
                Vector<double> products2 = Vector.Multiply(leftValues2, rightValues2);
                sums2 = Vector.Add(sums2, products2);
            }

        }

        Vector<double> sums = Vector.Add(sums1, sums2);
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

    // activated[i] = sum[i] × multiplier / 32768, rounded, then limited to 0 ... 127 (H1)
    public static void CReLU(ReadOnlySpan<short> sum, Span<byte> activated, short multiplier)
    {
        if (sum.Length % Vector<byte>.Count != 0)
        {
            CReLUSse(sum, activated, multiplier);
            return;
        }

        var multipliers = new Vector<short>(multiplier);
        Vector<short> zeros = Vector<short>.Zero;

        fixed (short* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += Vector<byte>.Count)
            {
                Vector<short> values1 = Vector.Load(sumPointer + i);
                Vector<short> values2 = Vector.Load(sumPointer + i + Vector<short>.Count);

                values1 = MultiplyHighRoundScale(values1, multipliers);
                values2 = MultiplyHighRoundScale(values2, multipliers);

                values1 = Vector.Max(values1, zeros);
                values2 = Vector.Max(values2, zeros);

                // Two registers of int16 to one of int8; everything above 127 becomes 127
                Vector<sbyte> packed = PackSignedSaturate(values1, values2);

                Vector.Store(Vector.AsVectorByte(packed), activatedPointer + i);
            }

        }

    }

    // The same for int32 sums (H2, H3). First they become int16; a sum that does not fit stays at the int16
    // limit. That changes nothing: the limit / scale is still above 127 (scales are about 65, up to 258 is fine).
    public static void CReLU(ReadOnlySpan<int> sum, Span<byte> activated, short multiplier)
    {
        if (sum.Length % Vector<byte>.Count != 0)
        {
            CReLUSse(sum, activated, multiplier);
            return;
        }

        var multipliers = new Vector<short>(multiplier);
        Vector<short> zeros = Vector<short>.Zero;

        fixed (int* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += Vector<byte>.Count)
            {
                Vector<int> sums1 = Vector.Load(sumPointer + i);
                Vector<int> sums2 = Vector.Load(sumPointer + i + Vector<int>.Count);
                Vector<int> sums3 = Vector.Load(sumPointer + i + 2 * Vector<int>.Count);
                Vector<int> sums4 = Vector.Load(sumPointer + i + 3 * Vector<int>.Count);

                // Four registers of int32 to two of int16
                Vector<short> values1 = PackSignedSaturate(sums1, sums2);
                Vector<short> values2 = PackSignedSaturate(sums3, sums4);

                values1 = MultiplyHighRoundScale(values1, multipliers);
                values2 = MultiplyHighRoundScale(values2, multipliers);

                values1 = Vector.Max(values1, zeros);
                values2 = Vector.Max(values2, zeros);

                // Two registers of int16 to one of int8; everything above 127 becomes 127
                Vector<sbyte> packed = PackSignedSaturate(values1, values2);

                Vector.Store(Vector.AsVectorByte(packed), activatedPointer + i);
            }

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

    // ---- rows that do not fill AVX2 registers: always SSE ----

    private static void CReLUSse(ReadOnlySpan<short> sum, Span<byte> activated, short multiplier)
    {
        Vector128<short> multipliers = Vector128.Create(multiplier);
        Vector128<short> zeros = Vector128<short>.Zero;

        fixed (short* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += SseBytes)
            {
                Vector128<short> values1 = Sse2.LoadVector128(sumPointer + i);
                Vector128<short> values2 = Sse2.LoadVector128(sumPointer + i + SseShorts);

                values1 = Ssse3.MultiplyHighRoundScale(values1, multipliers);
                values2 = Ssse3.MultiplyHighRoundScale(values2, multipliers);

                values1 = Sse2.Max(values1, zeros);
                values2 = Sse2.Max(values2, zeros);

                Vector128<sbyte> packed = Sse2.PackSignedSaturate(values1, values2);

                Sse2.Store(activatedPointer + i, packed.AsByte());
            }

        }

    }

    private static void CReLUSse(ReadOnlySpan<int> sum, Span<byte> activated, short multiplier)
    {
        Vector128<short> multipliers = Vector128.Create(multiplier);
        Vector128<short> zeros = Vector128<short>.Zero;

        fixed (int* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += SseBytes)
            {
                Vector128<int> sums1 = Sse2.LoadVector128(sumPointer + i);
                Vector128<int> sums2 = Sse2.LoadVector128(sumPointer + i + SseInts);
                Vector128<int> sums3 = Sse2.LoadVector128(sumPointer + i + 2 * SseInts);
                Vector128<int> sums4 = Sse2.LoadVector128(sumPointer + i + 3 * SseInts);

                Vector128<short> values1 = Sse2.PackSignedSaturate(sums1, sums2);
                Vector128<short> values2 = Sse2.PackSignedSaturate(sums3, sums4);

                values1 = Ssse3.MultiplyHighRoundScale(values1, multipliers);
                values2 = Ssse3.MultiplyHighRoundScale(values2, multipliers);

                values1 = Sse2.Max(values1, zeros);
                values2 = Sse2.Max(values2, zeros);

                Vector128<sbyte> packed = Sse2.PackSignedSaturate(values1, values2);

                Sse2.Store(activatedPointer + i, packed.AsByte());
            }

        }

    }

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

    // left[i] × right[i] / 32768, rounded
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<short> MultiplyHighRoundScale(Vector<short> left, Vector<short> right)
    {
        if (Avx2.IsSupported)
        {
            Vector256<short> wide = Avx2.MultiplyHighRoundScale(left.AsVector256(), right.AsVector256());
            return wide.AsVector();
        }

        Vector128<short> narrow = Ssse3.MultiplyHighRoundScale(left.AsVector128(), right.AsVector128());
        return narrow.AsVector();
    }

    // Two registers of int32 to one of int16: first left, then right; what does not fit stays at the limit.
    // The AVX2 instruction works on each half of the registers alone and gives the blocks
    // (left 1, right 1, left 2, right 2); swapping the two in the middle puts them in order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<short> PackSignedSaturate(Vector<int> left, Vector<int> right)
    {
        if (Avx2.IsSupported)
        {
            Vector256<short> blocks = Avx2.PackSignedSaturate(left.AsVector256(), right.AsVector256());
            Vector256<long> ordered = Avx2.Permute4x64(blocks.AsInt64(), SwapMiddleBlocks);
            return ordered.AsInt16().AsVector();
        }

        Vector128<short> narrow = Sse2.PackSignedSaturate(left.AsVector128(), right.AsVector128());
        return narrow.AsVector();
    }

    // Two registers of int16 to one of int8
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<sbyte> PackSignedSaturate(Vector<short> left, Vector<short> right)
    {
        if (Avx2.IsSupported)
        {
            Vector256<sbyte> blocks = Avx2.PackSignedSaturate(left.AsVector256(), right.AsVector256());
            Vector256<long> ordered = Avx2.Permute4x64(blocks.AsInt64(), SwapMiddleBlocks);
            return ordered.AsSByte().AsVector();
        }

        Vector128<sbyte> narrow = Sse2.PackSignedSaturate(left.AsVector128(), right.AsVector128());
        return narrow.AsVector();
    }
}
