namespace BabuEgo;

// Evaluation without a network: material only. Where the pieces stand is not judged here:
// that is what the engine's own network (NnueEval) learns from the engine's own games.
// With a network the search does not come here: it calls NnueEval with its accumulators (Searcher.Evaluate).
// The score is in centipawns, from the side to move's point of view
// (positive = good for the side to move), as negamax expects.
public static class Eval
{
    // Indexed by Piece (Pawn..King). The king has no material value.
    public static readonly int[] PieceValue = { 100, 320, 330, 500, 900, 0 };

    // Datagen without a network (generation 0) adds a small pseudo-random amount (±NoiseRange cp) per
    // position, from its hash key and NoiseSeed (new for every game). It carries no chess knowledge: it only
    // breaks the ties between moves that material alone cannot tell apart, so the games do not shuffle
    // into repetitions. The same position always gets the same amount within a game, so the search
    // stays consistent. Normal play leaves it off.
    public static bool AddNoise;
    public static ulong NoiseSeed;
    private const int NoiseRange = 20;

    public static int Evaluate(in Pos pos)
    {
        int score = Material(in pos);
        if (AddNoise)
        {
            score += Noise(pos.HashKey);
        }

        return score;
    }

    // Material balance from the side to move's point of view
    private static int Material(in Pos pos)
    {
        int white = 0;
        for (int piece = Piece.Pawn; piece < Piece.King; piece++)
        {
            int count = BitOps.PopCount(pos.Pieces(Color.White, piece)) - BitOps.PopCount(pos.Pieces(Color.Black, piece));
            white += count * PieceValue[piece];
        }

        return pos.SideToMove == Color.White ? white : -white;
    }

    // -NoiseRange .. +NoiseRange, spread evenly (golden-ratio multiplier mixes the bits of the key)
    private static int Noise(ulong key)
    {
        ulong mixed = (key ^ NoiseSeed) * 0x9E3779B97F4A7C15UL;
        return (int)((mixed >> 32) % (2 * NoiseRange + 1)) - NoiseRange;
    }
}
