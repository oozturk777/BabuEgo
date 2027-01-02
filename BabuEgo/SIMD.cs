using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace BabuEgo;

// Vector loops over rows of numbers: double for the trainer (NnueMath), int16 / int8 for the engine (EvalNnue).
// A 128-bit register holds 2 doubles, 8 int16 (short) or 16 int8 (sbyte, byte), so every step of a loop
// works on 2, 8 or 16 numbers at once. Used instructions:
//   double: LoadVector128 / Store (movupd), Add (addpd), Subtract (subpd), Multiply (mulpd), Divide (divpd),
//           Sqrt (sqrtpd), Min (minpd), Max (maxpd),
//   int:    LoadVector128 / Store (movdqu), Add (paddw, paddd), Subtract (psubw), Max (pmaxsw),
//           MultiplyHighRoundScale (pmulhrsw), PackSignedSaturate (packssdw, packsswb),
//           MultiplyAddAdjacent (pmaddubsw, pmaddwd), Shuffle (pshufd).
// Needs SSE2 (every x64 CPU) and SSSE3 (pmulhrsw, pmaddubsw).
//
// The rows are as long as an NNUE layer: always a multiple of 16 numbers (SizeCheck).
public static unsafe class SIMD
{
    public const int DoublesPerVector = 2;
    public const int IntsPerVector = 4;
    public const int ShortsPerVector = 8;
    public const int BytesPerVector = 16;

    // pshufd control bytes (2 bits per element, element 0 in the lowest bits)
    private const byte SwapHalves = 0x4E;      // (2, 3, 0, 1)
    private const byte SwapNeighbors = 0xB1;   // (1, 0, 3, 2)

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

    // ---- int16 / int8: the engine ----

    // sum[i] += row[i]
    public static void Add(Span<short> sum, ReadOnlySpan<short> row)
    {
        fixed (short* sumPointer = sum)
        fixed (short* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += ShortsPerVector)
            {
                Vector128<short> sums = Sse2.LoadVector128(sumPointer + i);
                Vector128<short> values = Sse2.LoadVector128(rowPointer + i);

                sums = Sse2.Add(sums, values);

                Sse2.Store(sumPointer + i, sums);
            }

        }

    }

    // sum[i] -= row[i]
    public static void Subtract(Span<short> sum, ReadOnlySpan<short> row)
    {
        fixed (short* sumPointer = sum)
        fixed (short* rowPointer = row)
        {
            for (int i = 0; i < sum.Length; i += ShortsPerVector)
            {
                Vector128<short> sums = Sse2.LoadVector128(sumPointer + i);
                Vector128<short> values = Sse2.LoadVector128(rowPointer + i);

                sums = Sse2.Subtract(sums, values);

                Sse2.Store(sumPointer + i, sums);
            }

        }

    }

    // activated[i] = sum[i] × multiplier / 32768, rounded, then limited to 0 ... 127
    public static void CReLU(ReadOnlySpan<short> sum, Span<byte> activated, short multiplier)
    {
        Vector128<short> multipliers = Vector128.Create(multiplier);
        Vector128<short> zeros = Vector128<short>.Zero;

        fixed (short* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += BytesPerVector)
            {
                Vector128<short> values1 = Sse2.LoadVector128(sumPointer + i);
                Vector128<short> values2 = Sse2.LoadVector128(sumPointer + i + ShortsPerVector);

                values1 = Ssse3.MultiplyHighRoundScale(values1, multipliers);
                values2 = Ssse3.MultiplyHighRoundScale(values2, multipliers);

                values1 = Sse2.Max(values1, zeros);
                values2 = Sse2.Max(values2, zeros);

                // 2 × 8 int16 to 16 int8; everything above 127 becomes 127
                Vector128<sbyte> packed = Sse2.PackSignedSaturate(values1, values2);

                Sse2.Store(activatedPointer + i, packed.AsByte());
            }

        }

    }

    // The same for int32 sums. First they become int16; a sum that does not fit stays at the int16 limit.
    // That changes nothing: the limit / scale is still above 127 (Network keeps the scale small enough).
    public static void CReLU(ReadOnlySpan<int> sum, Span<byte> activated, short multiplier)
    {
        Vector128<short> multipliers = Vector128.Create(multiplier);
        Vector128<short> zeros = Vector128<short>.Zero;

        fixed (int* sumPointer = sum)
        fixed (byte* activatedPointer = activated)
        {
            for (int i = 0; i < sum.Length; i += BytesPerVector)
            {
                Vector128<int> sums1 = Sse2.LoadVector128(sumPointer + i);
                Vector128<int> sums2 = Sse2.LoadVector128(sumPointer + i + IntsPerVector);
                Vector128<int> sums3 = Sse2.LoadVector128(sumPointer + i + 2 * IntsPerVector);
                Vector128<int> sums4 = Sse2.LoadVector128(sumPointer + i + 3 * IntsPerVector);

                // 4 × 4 int32 to 2 × 8 int16
                Vector128<short> values1 = Sse2.PackSignedSaturate(sums1, sums2);
                Vector128<short> values2 = Sse2.PackSignedSaturate(sums3, sums4);

                values1 = Ssse3.MultiplyHighRoundScale(values1, multipliers);
                values2 = Ssse3.MultiplyHighRoundScale(values2, multipliers);

                values1 = Sse2.Max(values1, zeros);
                values2 = Sse2.Max(values2, zeros);

                // 2 × 8 int16 to 16 int8; everything above 127 becomes 127
                Vector128<sbyte> packed = Sse2.PackSignedSaturate(values1, values2);

                Sse2.Store(activatedPointer + i, packed.AsByte());
            }

        }

    }

    // Σ left[i] × right[i], left 0 ... 127.
    // pmaddubsw adds two products into an int16: at most 2 × 127 × 127 = 32258, so it never overflows.
    public static int Dot(ReadOnlySpan<byte> left, ReadOnlySpan<sbyte> right)
    {
        Vector128<short> ones = Vector128.Create((short)1);
        Vector128<int> sums = Vector128<int>.Zero;

        fixed (byte* leftPointer = left)
        fixed (sbyte* rightPointer = right)
        {
            for (int i = 0; i < left.Length; i += BytesPerVector)
            {
                Vector128<byte> leftValues = Sse2.LoadVector128(leftPointer + i);
                Vector128<sbyte> rightValues = Sse2.LoadVector128(rightPointer + i);

                Vector128<short> pairs = Ssse3.MultiplyAddAdjacent(leftValues, rightValues);   // 16 products to 8 int16
                Vector128<int> fours = Sse2.MultiplyAddAdjacent(pairs, ones);                  // 8 int16 to 4 int32
                sums = Sse2.Add(sums, fours);
            }

        }

        // sums = (s0, s1, s2, s3)
        Vector128<int> swapped = Sse2.Shuffle(sums, SwapHalves);   // (s2, s3, s0, s1)
        sums = Sse2.Add(sums, swapped);                            // (s0+s2, s1+s3, ...)
        swapped = Sse2.Shuffle(sums, SwapNeighbors);               // (s1+s3, ...)
        sums = Sse2.Add(sums, swapped);                            // (s0+s1+s2+s3, ...)
        return sums.ToScalar();
    }
}
