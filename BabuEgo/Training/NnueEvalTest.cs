using System.Diagnostics;

namespace BabuEgo;

// Checks the engine's integer network against the trainer (UCI command "nnueevaltest <network> <data> [positions]"):
//   1. trainer: the engine's evaluation (integers, from Pos bitboards) against the trainer's Forward
//               (double, from the data line), in centipawns: average and largest difference, and the
//               average difference of the balanced positions (trainer score up to BalancedScore),
//   2. mirror:  the color-swapped, mirrored position must get the same evaluation,
//   3. incremental: after every legal move (and every reply, for the first positions) the
//               accumulators updated move by move (EvalNnue.Update, as in the search) must give
//               exactly the same output as accumulators computed from scratch,
//   4. speed:   evaluations per second.
// The command loads the network for the test and unloads it at the end.
public static class NnueEvalTest
{
    public const int DefaultPositions = 10 * 1000;
    private const double BalancedScore = 200.0;
    private const int MaxReportedErrors = 5;
    private const double SpeedSeconds = 2.0;
    private const int TwoPlyPositions = 1000;   // replies too: two updates in a row

    private static NnueWeights trainerWeights;   // static: too big for the stack (see NnueWeights)

    public static void Run(string networkPath, string dataPath, int positionCount, Action<string> output)
    {
        if (!File.Exists(networkPath) || !File.Exists(dataPath))
        {
            output("info string nnueevaltest missing file");
            return;
        }

        NnueFile.Load(networkPath, out trainerWeights);
        EvalNnue.Load(networkPath);

        var positions = new List<Pos>();
        double maxDifference = 0.0;
        double differenceSum = 0.0;
        double signedSum = 0.0;
        double balancedSum = 0.0;
        int balanced = 0;
        int mirrorErrors = 0;
        long absScoreSum = 0;

        foreach (string line in File.ReadLines(dataPath).Take(positionCount))
        {
            if (!TrainingData.TryParseLine(line, out TrainingPosition position))
            {
                continue;
            }

            var pos = new Pos(line.Split('|')[0].Trim());
            positions.Add(pos);

            NnueMath.Forward(in trainerWeights, in position, out NnueForward forward);
            double trainerCp = forward.Output * NnueConfig.OutputScale;
            int engineScore = EvaluateFromScratch(in pos);
            absScoreSum += Math.Abs(engineScore);

            double difference = Math.Abs(engineScore - trainerCp);
            maxDifference = Math.Max(maxDifference, difference);
            differenceSum += difference;
            signedSum += engineScore - trainerCp;
            if (Math.Abs(trainerCp) <= BalancedScore)
            {
                balancedSum += difference;
                balanced++;
            }

            var mirrored = new Pos(NnueTest.MirrorLine(line).Split('|')[0].Trim());
            if (EvaluateFromScratch(in mirrored) != engineScore)
            {
                mirrorErrors++;
                if (mirrorErrors <= MaxReportedErrors)
                {
                    output($"info string nnueevaltest mirror mismatch: {line.Split('|')[0].Trim()}");
                }

            }

        }

        int count = Math.Max(positions.Count, 1);
        output($"info string nnueevaltest positions {positions.Count} difference to trainer: average {differenceSum / count:F2} cp, max {maxDifference:F1} cp, signed average {signedSum / count:F2} cp");
        output($"info string nnueevaltest balanced positions {balanced} average difference {balancedSum / Math.Max(balanced, 1):F2} cp");
        output($"info string nnueevaltest mirror errors {mirrorErrors}, |eval| avg {absScoreSum / count} cp");

        IncrementalCheck(positions, output);

        // Speed: evaluate the positions again and again for a while
        long evaluations = 0;
        long checksum = 0;
        var watch = Stopwatch.StartNew();
        while (watch.Elapsed.TotalSeconds < SpeedSeconds)
        {
            foreach (Pos pos in positions)
            {
                checksum += EvaluateFromScratch(in pos);
                evaluations++;
            }

        }

        watch.Stop();
        output($"info string nnueevaltest speed {evaluations / watch.Elapsed.TotalSeconds:F0} evaluations/s (checksum {checksum})");

        EvalNnue.Unload();
    }

    // Centipawns from the side to move's point of view, accumulators computed from scratch
    private static int EvaluateFromScratch(in Pos pos)
    {
        var accumulator = new Accumulator();
        EvalNnue.Refresh(in pos, ref accumulator);
        return EvalNnue.Evaluate(pos.SideToMove, ref accumulator);
    }

    // The raw network output, accumulators computed from scratch
    private static int ForwardFromScratch(in Pos pos)
    {
        var accumulator = new Accumulator();
        EvalNnue.Refresh(in pos, ref accumulator);
        return EvalNnue.Forward(pos.SideToMove, ref accumulator);
    }

    // Updated accumulators against accumulators from scratch, after one move and after a reply
    private static void IncrementalCheck(List<Pos> positions, Action<string> output)
    {
        var root = new Accumulator();
        var child = new Accumulator();
        var grandchild = new Accumulator();
        long checkedPositions = 0;
        int different = 0;

        void Compare(ref Accumulator updated, in Pos position)
        {
            checkedPositions++;
            if (EvalNnue.Forward(position.SideToMove, ref updated) != ForwardFromScratch(in position))
            {
                different++;
                if (different <= MaxReportedErrors)
                {
                    output($"info string nnueevaltest incremental mismatch: hash {position.HashKey:X16}");
                }

            }

        }

        for (int k = 0; k < positions.Count; k++)
        {
            Pos pos = positions[k];
            EvalNnue.Refresh(in pos, ref root);

            var moves = new MoveList();
            MoveGen.GenerateAll(in pos, ref moves);
            int color = pos.SideToMove;
            for (int m = 0; m < moves.Count; m++)
            {
                if (!pos.MakeMove(color, moves[m], ref child, out UnmakeInfo undo))
                {
                    continue;
                }

                EvalNnue.Update(in root, ref child);
                Compare(ref child, in pos);

                if (k < TwoPlyPositions)
                {
                    var replies = new MoveList();
                    MoveGen.GenerateAll(in pos, ref replies);
                    int colorX = pos.SideToMove;
                    for (int r = 0; r < replies.Count; r++)
                    {
                        if (!pos.MakeMove(colorX, replies[r], ref grandchild, out UnmakeInfo replyUndo))
                        {
                            continue;
                        }

                        EvalNnue.Update(in child, ref grandchild);
                        Compare(ref grandchild, in pos);
                        pos.UnmakeMove(colorX, replies[r], in replyUndo);
                    }

                }

                pos.UnmakeMove(color, moves[m], in undo);
            }

        }

        output($"info string nnueevaltest incremental positions {checkedPositions} different {different}");
    }
}
