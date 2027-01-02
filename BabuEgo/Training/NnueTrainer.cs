using System.Diagnostics;

namespace BabuEgo;

// Trains the network (UCI command "nnuetrain <folder> <network> [maxEpochs] [seed]").
// <folder> is written by "nnuesplit" (see TrainingFiles); only one of its files is in memory at a time.
//
// Every epoch: take the training files in random order, read one, shuffle its positions, and for
// every batch of BatchSize positions add up the gradients and take one Adam step. The batches do not
// stop at the end of a file: an unfinished batch goes on with the next file.
// At the end of the epoch: the loss on the validation positions.
// The best network (lowest validation loss) is saved as <network>, the latest as <network>.last.
// When the validation loss does not improve, the learning rate is multiplied by LearningRateDrop;
// after Patience epochs in a row without improvement, or after maxEpochs, the training stops.
public static class NnueTrainer
{
    private const int ProgressBatches = 50;     // print progress every this many batches
    private const string LastSuffix = ".last";

    // Static: too big for the stack (see NnueWeights)
    private static NnueWeights weights;
    private static NnueWeights grad;      // the gradient of every weight, summed over a batch

    public static void Run(string folder, string networkPath, int maxEpochs, int seed, Action<string> output)
    {
        string validationPath = TrainingFiles.ValidationPath(folder);
        if (!File.Exists(validationPath))
        {
            output($"info string nnuetrain missing file {validationPath} (nnuesplit writes the folder)");
            return;
        }

        string[] trainPaths = TrainingFiles.TrainPaths(folder);
        long trainCount = 0;
        long largestFile = 1;
        foreach (string path in trainPaths)
        {
            long positions = TrainingFiles.CountPositions(path);
            trainCount += positions;
            largestFile = Math.Max(largestFile, positions);
        }

        // The only positions in memory: one training file, or one piece of the validation file
        var buffer = new TrainingPosition[largestFile];
        output($"info string nnuetrain train {trainCount} validation {TrainingFiles.CountPositions(validationPath)} files {trainPaths.Length} batch {NnueConfig.BatchSize} lr {NnueConfig.LearningRate} K {NnueConfig.EvalK} lambda {NnueConfig.Lambda}");

        weights.Randomize(seed);
        var adam = new NnueAdam();
        var random = new Random(seed + 1);

        double learningRate = NnueConfig.LearningRate;
        double bestValidationLoss = ValidationLoss(in weights, validationPath, buffer);
        int epochsWithoutImprovement = 0;
        output($"info string nnuetrain epoch 0 validation loss {bestValidationLoss:F6}");

        for (int epoch = 1; epoch <= maxEpochs; epoch++)
        {
            var watch = Stopwatch.StartNew();
            Shuffle(trainPaths, trainPaths.Length, random);

            double trainLoss = 0.0;
            long done = 0;         // positions of this epoch
            int batchCount = 0;    // positions in the current batch; not reset at the end of a file
            grad.Clear();

            foreach (string path in trainPaths)
            {
                int count;
                using (FileStream file = TrainingFiles.OpenFile(path))
                {
                    count = TrainingFiles.Read(file, buffer);
                }

                Shuffle(buffer, count, random);

                for (int i = 0; i < count; i++)
                {
                    // 1. Forward: the network's prediction for this position (layer values and output into forward)
                    NnueMath.Forward(in weights, in buffer[i], out NnueForward forward);

                    // 2. Error: the loss of this position
                    trainLoss += NnueMath.Loss(forward.Output, in buffer[i]);

                    // 3. CalcGrads: the gradient of every weight for this position, added to grad
                    NnueMath.CalcGrads(in weights, in buffer[i], in forward, ref grad);
                    batchCount++;
                    done++;

                    if (batchCount < NnueConfig.BatchSize)
                    {
                        continue;
                    }

                    // 4. Update: every weight one step against the batch's average gradient
                    adam.Step(ref weights, in grad, batchCount, learningRate);
                    grad.Clear();
                    batchCount = 0;

                    if (done % (ProgressBatches * NnueConfig.BatchSize) == 0)
                    {
                        double speed = done / Math.Max(watch.Elapsed.TotalSeconds, 0.001);
                        output($"info string nnuetrain epoch {epoch} positions {done} loss {trainLoss / done:F6} positions/s {speed:F0}");
                    }

                }

            }

            // The last, smaller batch of the epoch
            if (batchCount > 0)
            {
                adam.Step(ref weights, in grad, batchCount, learningRate);
            }

            trainLoss /= Math.Max(done, 1);
            double validationLoss = ValidationLoss(in weights, validationPath, buffer);
            watch.Stop();

            NnueFile.Save(in weights, networkPath + LastSuffix);

            string note;
            if (validationLoss < bestValidationLoss)
            {
                bestValidationLoss = validationLoss;
                epochsWithoutImprovement = 0;
                NnueFile.Save(in weights, networkPath);
                note = "best, saved";
            }
            else
            {
                epochsWithoutImprovement++;
                learningRate *= NnueConfig.LearningRateDrop;
                note = $"no improvement {epochsWithoutImprovement}, lr now {learningRate:E1}";
            }

            output($"info string nnuetrain epoch {epoch} train loss {trainLoss:F6} validation loss {validationLoss:F6} time {watch.Elapsed.TotalSeconds:F0} s ({note})");

            if (epochsWithoutImprovement >= NnueConfig.Patience)
            {
                output($"info string nnuetrain stopped: {NnueConfig.Patience} epochs without improvement");
                break;
            }

        }

        output($"info string nnuetrain done, best validation loss {bestValidationLoss:F6}, network {networkPath}");
    }

    // Reads the validation file piece by piece into the same buffer
    private static double ValidationLoss(in NnueWeights weights, string path, TrainingPosition[] buffer)
    {
        double loss = 0.0;
        long total = 0;

        using FileStream file = TrainingFiles.OpenFile(path);
        int count = TrainingFiles.Read(file, buffer);
        while (count > 0)
        {
            for (int i = 0; i < count; i++)
            {
                NnueMath.Forward(in weights, in buffer[i], out NnueForward forward);
                loss += NnueMath.Loss(forward.Output, in buffer[i]);
            }

            total += count;
            count = TrainingFiles.Read(file, buffer);
        }

        return loss / Math.Max(total, 1);
    }

    // Fisher–Yates on the first count items: every order equally likely
    private static void Shuffle<T>(T[] items, int count, Random random)
    {
        for (int i = count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (items[i], items[j]) = (items[j], items[i]);
        }

    }
}
