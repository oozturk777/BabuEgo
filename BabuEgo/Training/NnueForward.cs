namespace BabuEgo;

// The layer values of one position: NnueMath.Forward writes them (out), NnueMath.CalcGrads reads
// them (in). A struct with inline arrays: no heap objects, passed by reference, never copied.
//
// Every layer has a Sum (weighted sum + bias, before CReLU) and an Activated value
// (Activated = CReLU(Sum), what the next layer gets). H1 has two accumulators, one per point of view:
//   White: the pieces as white sees them,
//   Black: the pieces as black sees them (colors swapped, squares mirrored).
// They do not depend on the side to move; only H2 picks which one meets H2WeightsStm.
public struct NnueForward
{
    public InlineArrayNnueH1<double> H1WhiteSum;
    public InlineArrayNnueH1<double> H1BlackSum;
    public InlineArrayNnueH1<double> H1WhiteActivated;
    public InlineArrayNnueH1<double> H1BlackActivated;

    public InlineArrayNnueH2<double> H2Sum;
    public InlineArrayNnueH2<double> H2Activated;

    public InlineArrayNnueH3<double> H3Sum;
    public InlineArrayNnueH3<double> H3Activated;

    public double Output;
}
