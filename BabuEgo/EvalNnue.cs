namespace BabuEgo;

// The engine's own network, evaluated in float (design: docs/NNUE.md).
// The exe carries its network (LoadEmbedded at start); the UCI option EvalFile loads another
// "YNN0" file of the trainer. Without a network the engine uses material only (Eval).
//
// Two ways to get the H1 accumulators:
//   - Refresh: from scratch, from the pieces on the board (the search root),
//   - Update:  from the parent's accumulator and the move (in the search, when an evaluation needs it).
// The layers after H1 are the same for both (Forward(color, ref Accumulator)).
//
// The vector loops are in SIMD (SSE2, 4 floats at a time).
//
// Same layout and names as the trainer (NnueForward): two H1 accumulators, White and Black;
// only H2 picks which one meets H2WeightsStm.
public static class EvalNnue
{
    // Keeps network scores clear of the mate scores
    private const int MaxEval = Searcher.MateBound - 1;

    private static readonly float OutputScale = (float)NnueConfig.OutputScale;

    private static Network network = new Network();   // empty until Load

    public static bool IsLoaded { get; private set; }

    // Reads a YNN0 file; throws if the file is missing or does not fit this build
    public static void Load(string path)
    {
        network = Network.Load(path);
        IsLoaded = true;
    }

    // The network inside the exe. Returns its name, or "" if this build has none (then nothing is loaded).
    public static string LoadEmbedded()
    {
        string name = Network.EmbeddedName();
        if (name.Length == 0)
        {
            Unload();
            return "";
        }

        network = Network.LoadEmbedded(name);
        IsLoaded = true;
        return name;
    }

    public static void Unload()
    {
        network = new Network();
        IsLoaded = false;
    }

    // Centipawns from the side to move's point of view, from ready accumulators
    public static int Evaluate(int color, ref Accumulator accumulator)
    {
        int score = (int)MathF.Round(Forward(color, ref accumulator) * OutputScale);
        return Math.Clamp(score, -MaxEval, MaxEval);
    }

    // H1 from scratch: bias + one row per piece, once from white's and once from black's point of view
    public static void Refresh(in Pos pos, ref Accumulator accumulator)
    {
        accumulator.IsReady = true;

        for (int j = 0; j < NnueConfig.H1; j++)
        {
            accumulator.White[j] = network.InputBias[j];
            accumulator.Black[j] = network.InputBias[j];
        }

        for (int color = 0; color < Color.Count; color++)
        {
            for (int piece = 0; piece < Piece.Count; piece++)
            {
                BitBoard pieces = pos.Pieces(color, piece);
                while (pieces != 0)
                {
                    int square = BitOps.PopLsb(ref pieces);
                    AddPiece(ref accumulator, color, piece, square);
                }
            }
        }
    }

    // Brings the accumulator of 'ply' up to date: from the last ready one on the way here, move by move.
    // Usually that is the parent's; further back if nodes on the way were not evaluated (in check).
    // The root's (ply 0) is always ready.
    public static void ApplyChanges(Accumulator[] accumulators, int ply)
    {
        int ready = ply;
        while (!accumulators[ready].IsReady)
        {
            ready--;
        }

        for (int i = ready + 1; i <= ply; i++)
        {
            Update(in accumulators[i - 1], ref accumulators[i]);
        }
    }

    // Computes the child's sums: the parent's plus the move noted in the child (child.Move, played by child.Color).
    // Only the rows of the pieces that move change (at most 2 removed, 2 added). The parent must be ready.
    public static void Update(in Accumulator parent, ref Accumulator child)
    {
        Move move = child.Move;
        int color = child.Color;
        int colorX = color ^ 1;

        // Copies all H1 sums (struct copy); the parent stays as it is
        child.White = parent.White;
        child.Black = parent.Black;
        child.IsReady = true;

        if (move == Move.None)
        {
            return;   // null move: no piece moved
        }

        if (move.IsCapture)
        {
            SubPiece(ref child, colorX, move.CapturedPiece, Pos.CapturedSquare(move, color));
        }

        SubPiece(ref child, color, move.MovingPiece, move.From);

        if (move.IsPromotion)
        {
            AddPiece(ref child, color, move.PromotionPiece, move.To);
        }
        else
        {
            AddPiece(ref child, color, move.MovingPiece, move.To);
        }

        if (move.Flag == MoveFlag.ShortCastle || move.Flag == MoveFlag.LongCastle)
        {
            Pos.CastlingRookSquares(move.To, out int rookFrom, out int rookTo);
            SubPiece(ref child, color, Piece.Rook, rookFrom);
            AddPiece(ref child, color, Piece.Rook, rookTo);
        }

    }

    // The layers after H1: CReLU, H2 (stm / notStm weights), H3, output.
    // The raw network output: × OutputScale = centipawns
    public static float Forward(int color, ref Accumulator accumulator)
    {
        // Structs: they live on the stack, nothing is allocated
        var h1StmActivated = new InlineArrayNnueH1<float>();
        var h1NotStmActivated = new InlineArrayNnueH1<float>();
        var h2Activated = new InlineArrayNnueH2<float>();
        var h3Activated = new InlineArrayNnueH3<float>();

        // H1 activation: the side to move's accumulator meets H2WeightsStm, the other one H2WeightsNotStm
        if (color == Color.White)
        {
            SIMD.CReLU(accumulator.White, h1StmActivated);
            SIMD.CReLU(accumulator.Black, h1NotStmActivated);
        }
        else
        {
            SIMD.CReLU(accumulator.Black, h1StmActivated);
            SIMD.CReLU(accumulator.White, h1NotStmActivated);
        }

        // H2: one bias
        for (int i = 0; i < NnueConfig.H2; i++)
        {
            float sum = network.H2Bias[i]
                        + SIMD.Dot(network.H2WeightsStm[i], h1StmActivated)
                        + SIMD.Dot(network.H2WeightsNotStm[i], h1NotStmActivated);
            h2Activated[i] = CReLU(sum);
        }

        // H3
        for (int i = 0; i < NnueConfig.H3; i++)
        {
            float sum = network.H3Bias[i] + SIMD.Dot(network.H3Weights[i], h2Activated);
            h3Activated[i] = CReLU(sum);
        }

        // Output
        return network.OutputBias + SIMD.Dot(network.OutputWeights, h3Activated);
    }

    // Adds the piece's input row to both accumulators
    private static void AddPiece(ref Accumulator accumulator, int color, int piece, int square)
    {
        int whiteIndex = NnueConfig.WhiteIndex(color, piece, square);
        SIMD.Add(accumulator.White, network.InputWeights[NnueConfig.IndexFor(Color.White, whiteIndex)]);
        SIMD.Add(accumulator.Black, network.InputWeights[NnueConfig.IndexFor(Color.Black, whiteIndex)]);
    }

    // Subtracts the piece's input row from both accumulators
    private static void SubPiece(ref Accumulator accumulator, int color, int piece, int square)
    {
        int whiteIndex = NnueConfig.WhiteIndex(color, piece, square);
        SIMD.Subtract(accumulator.White, network.InputWeights[NnueConfig.IndexFor(Color.White, whiteIndex)]);
        SIMD.Subtract(accumulator.Black, network.InputWeights[NnueConfig.IndexFor(Color.Black, whiteIndex)]);
    }

    private static float CReLU(float x)
    {
        return Math.Min(Math.Max(x, 0.0f), 1.0f);
    }
}
