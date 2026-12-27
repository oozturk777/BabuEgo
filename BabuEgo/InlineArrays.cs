using System.Runtime.CompilerServices;

namespace BabuEgo;

// Fixed-size arrays stored inline: the elements live inside the owning struct,
// with no separate heap array. Index them like normal arrays: a[i].
// They convert to Span<T> for Fill / Clear.

[InlineArray(2)]
public struct InlineArray2<T>
{
    private T element;
}

[InlineArray(6)]
public struct InlineArray6<T>
{
    private T element;
}

[InlineArray(32)]
public struct InlineArray32<T>
{
    private T element;
}

[InlineArray(64)]
public struct InlineArray64<T>
{
    private T element;
}

[InlineArray(128)]
public struct InlineArray128<T>
{
    private T element;
}

[InlineArray(256)]
public struct InlineArray256<T>
{
    private T element;
}

// Sized by the NNUE layers (NnueConfig): one element per input or per neuron.
// A matrix is an array of rows: InlineArrayNnueH3<InlineArrayNnueH2<double>> = [H3][H2].

[InlineArray(NnueConfig.Inputs)]
public struct InlineArrayNnueInputs<T>
{
    private T element;
}

[InlineArray(NnueConfig.H1)]
public struct InlineArrayNnueH1<T>
{
    private T element;
}

[InlineArray(NnueConfig.H2)]
public struct InlineArrayNnueH2<T>
{
    private T element;
}

[InlineArray(NnueConfig.H3)]
public struct InlineArrayNnueH3<T>
{
    private T element;
}

// Compile-time size checks: a constant difference stored in a uint must not be negative,
// so the build fails unless the difference is 0.
internal static class SizeCheck
{
    // PvPath.Capacity == Searcher.MaxPly
    public const uint PvPathFitsMaxPly1 = PvPath.Capacity - Searcher.MaxPly;
    public const uint PvPathFitsMaxPly2 = Searcher.MaxPly - PvPath.Capacity;

    // The NNUE layer sizes are whole SSE registers (NnueEval works 4 floats at a time)
    public const uint NnueH1FitsVector = 0u - NnueConfig.H1 % NnueEval.FloatsPerVector;
    public const uint NnueH2FitsVector = 0u - NnueConfig.H2 % NnueEval.FloatsPerVector;
    public const uint NnueH3FitsVector = 0u - NnueConfig.H3 % NnueEval.FloatsPerVector;
}
