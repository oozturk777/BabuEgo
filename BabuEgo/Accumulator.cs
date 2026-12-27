namespace BabuEgo;

// The H1 sums (bias + the rows of the pieces on the board, before CReLU) of one position,
// once as white sees the board and once as black sees it. They do not depend on the side to move.
// The search keeps one per ply: a move changes only the rows of the 2-4 pieces it moves,
// so the child's accumulator is the parent's plus and minus those rows (EvalNnue.Update).
//
// Pos.MakeMove only notes the move here (SetPending). The sums are computed when an evaluation
// needs them (EvalNnue.ApplyChanges): a move that is pruned first costs nothing.
public struct Accumulator
{
    public InlineArrayNnueH1<float> White;
    public InlineArrayNnueH1<float> Black;

    public bool IsReady;   // false: the sums do not contain Move yet
    public Move Move;      // the move that led from the parent to this position (Move.None: null move)
    public int Color;      // the side that made it

    public void SetPending(int color, Move move)
    {
        IsReady = false;
        Move = move;
        Color = color;
    }
}
