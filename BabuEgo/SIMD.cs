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
// Vector<T> has no method for three instructions that the engine needs. They are at the end of this class,
// with one branch for AVX2 and one for SSE. The JIT knows the CPU and removes the other branch.
//
// Rows are as long as an NNUE layer: always a multiple of RowUnit numbers (SizeCheck). An int8 row that is
// not a multiple of an AVX2 register (16, 48, ...) is done with SSE registers: methods ending in Sse.
public static unsafe class SIMD
{
    public const int RowUnit = 16;   // 16 int8 fill one SSE register

    private const int SseInts = 4;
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

    // activated[i] = sum[i] × multiplier, rounded, then limited to 0 ... 127 (H1: multiplier = 127 / scale)
    public static void CReLU(ReadOnlySpan<short> sum, Span<byte> activated, float multiplier)
    {
        if (sum.Length % Vector<byte>.Count != 0)
        {
            CReLUSse(sum, activated, multiplier);
            return;
        }

        var multipliers = new Vector<float>(multiplier);

        fixed (short* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += Vector<byte>.Count)
            {
                Vector<short> shorts1 = Vector.Load(sumPointer + i);
                Vector<short> shorts2 = Vector.Load(sumPointer + i + Vector<short>.Count);

                Vector.Widen(shorts1, out Vector<int> sums1, out Vector<int> sums2);
                Vector.Widen(shorts2, out Vector<int> sums3, out Vector<int> sums4);

                Vector<byte> result = CReLU(sums1, sums2, sums3, sums4, multipliers);

                Vector.Store(result, activatedPointer + i);
            }

        }

    }

    // The same for int32 sums (H2, H3: multiplier = 1 / scale)
    public static void CReLU(ReadOnlySpan<int> sum, Span<byte> activated, float multiplier)
    {
        if (sum.Length % Vector<byte>.Count != 0)
        {
            CReLUSse(sum, activated, multiplier);
            return;
        }

        var multipliers = new Vector<float>(multiplier);

        fixed (int* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += Vector<byte>.Count)
            {
                Vector<int> sums1 = Vector.Load(sumPointer + i);
                Vector<int> sums2 = Vector.Load(sumPointer + i + Vector<int>.Count);
                Vector<int> sums3 = Vector.Load(sumPointer + i + 2 * Vector<int>.Count);
                Vector<int> sums4 = Vector.Load(sumPointer + i + 3 * Vector<int>.Count);

                Vector<byte> result = CReLU(sums1, sums2, sums3, sums4, multipliers);

                Vector.Store(result, activatedPointer + i);
            }

        }

    }

    // Four registers of int32 sums to one register of int8 outputs
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<byte> CReLU(Vector<int> sums1, Vector<int> sums2, Vector<int> sums3, Vector<int> sums4,
                                      Vector<float> multipliers)
    {
        Vector<int> values1 = MultiplyRounded(sums1, multipliers);
        Vector<int> values2 = MultiplyRounded(sums2, multipliers);
        Vector<int> values3 = MultiplyRounded(sums3, multipliers);
        Vector<int> values4 = MultiplyRounded(sums4, multipliers);

        Vector<short> shorts1 = PackSignedSaturate(values1, values2);
        Vector<short> shorts2 = PackSignedSaturate(values3, values4);

        // Everything below 0 becomes 0
        shorts1 = Vector.Max(shorts1, Vector<short>.Zero);
        shorts2 = Vector.Max(shorts2, Vector<short>.Zero);

        // Everything above 127 becomes 127
        Vector<sbyte> packed = PackSignedSaturate(shorts1, shorts2);
        return Vector.AsVectorByte(packed);
    }

    // sums[i] × multipliers[i], rounded: + 0.5, then the fraction is dropped (negative results become 0 later)
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<int> MultiplyRounded(Vector<int> sums, Vector<float> multipliers)
    {
        var halves = new Vector<float>(0.5f);

        Vector<float> values = Vector.ConvertToSingle(sums);
        values = Vector.Multiply(values, multipliers);
        values = Vector.Add(values, halves);
        return Vector.ConvertToInt32(values);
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

    private static void CReLUSse(ReadOnlySpan<short> sum, Span<byte> activated, float multiplier)
    {
        Vector128<float> multipliers = Vector128.Create(multiplier);

        fixed (short* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += SseBytes)
            {
                Vector128<int> sums1 = Sse41.ConvertToVector128Int32(sumPointer + i);
                Vector128<int> sums2 = Sse41.ConvertToVector128Int32(sumPointer + i + SseInts);
                Vector128<int> sums3 = Sse41.ConvertToVector128Int32(sumPointer + i + 2 * SseInts);
                Vector128<int> sums4 = Sse41.ConvertToVector128Int32(sumPointer + i + 3 * SseInts);

                Vector128<byte> result = CReLUSse(sums1, sums2, sums3, sums4, multipliers);

                Sse2.Store(activatedPointer + i, result);
            }

        }

    }

    private static void CReLUSse(ReadOnlySpan<int> sum, Span<byte> activated, float multiplier)
    {
        Vector128<float> multipliers = Vector128.Create(multiplier);

        fixed (int* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += SseBytes)
            {
                Vector128<int> sums1 = Sse2.LoadVector128(sumPointer + i);
                Vector128<int> sums2 = Sse2.LoadVector128(sumPointer + i + SseInts);
                Vector128<int> sums3 = Sse2.LoadVector128(sumPointer + i + 2 * SseInts);
                Vector128<int> sums4 = Sse2.LoadVector128(sumPointer + i + 3 * SseInts);

                Vector128<byte> result = CReLUSse(sums1, sums2, sums3, sums4, multipliers);

                Sse2.Store(activatedPointer + i, result);
            }

        }

    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<byte> CReLUSse(Vector128<int> sums1, Vector128<int> sums2, Vector128<int> sums3,
                                            Vector128<int> sums4, Vector128<float> multipliers)
    {
        Vector128<int> values1 = MultiplyRoundedSse(sums1, multipliers);
        Vector128<int> values2 = MultiplyRoundedSse(sums2, multipliers);
        Vector128<int> values3 = MultiplyRoundedSse(sums3, multipliers);
        Vector128<int> values4 = MultiplyRoundedSse(sums4, multipliers);

        Vector128<short> shorts1 = Sse2.PackSignedSaturate(values1, values2);
        Vector128<short> shorts2 = Sse2.PackSignedSaturate(values3, values4);

        shorts1 = Sse2.Max(shorts1, Vector128<short>.Zero);
        shorts2 = Sse2.Max(shorts2, Vector128<short>.Zero);

        Vector128<sbyte> packed = Sse2.PackSignedSaturate(shorts1, shorts2);
        return packed.AsByte();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> MultiplyRoundedSse(Vector128<int> sums, Vector128<float> multipliers)
    {
        Vector128<float> halves = Vector128.Create(0.5f);

        Vector128<float> values = Sse2.ConvertToVector128Single(sums);
        values = Sse.Multiply(values, multipliers);
        values = Sse.Add(values, halves);
        return Sse2.ConvertToVector128Int32WithTruncation(values);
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
