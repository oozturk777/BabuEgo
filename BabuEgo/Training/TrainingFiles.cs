using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace BabuEgo;

// The training data on disk: a folder of small binary files, so the trainer never needs the whole
// data set in memory. Written once by the UCI command "nnuesplit <data> <folder> [seed]":
//   train_000.bin, train_001.bin, ...   every training position goes to a random one of these files
//   validation.bin                      the validation positions, in the order of the data file
// A file is a plain array of TrainingPosition records.
public static class TrainingFiles
{
    public const int PositionsPerFile = 1000 * 1000;   // on average: the positions are spread at random

    private const int WriteBufferSize = 1024 * 1024;   // per file; the disk writes long pieces instead of single records
    private const int ProgressLines = 5 * 1000 * 1000;
    private const string TrainPattern = "train_*.bin";
    private const string ValidationName = "validation.bin";
    private const string PartSuffix = ".part";         // the folder's name until it is complete

    private static readonly int RecordSize = Unsafe.SizeOf<TrainingPosition>();

    public static void Split(string dataPath, string folder, int seed, Action<string> output)
    {
        if (!File.Exists(dataPath))
        {
            output($"info string nnuesplit missing file {dataPath}");
            return;
        }

        string partFolder = folder + PartSuffix;
        if (Directory.Exists(folder) || Directory.Exists(partFolder))
        {
            output($"info string nnuesplit error: {folder} or {partFolder} exists already");
            return;
        }

        // First pass: the number of training positions gives the number of files
        long lines = 0;
        long trainLines = 0;
        foreach (string _ in File.ReadLines(dataPath))
        {
            if (!TrainingData.IsValidationLine(lines))
            {
                trainLines++;
            }

            lines++;
        }

        int fileCount = (int)((trainLines + PositionsPerFile - 1) / PositionsPerFile);
        output($"info string nnuesplit lines {lines} training files {fileCount}");

        Directory.CreateDirectory(partFolder);
        var trainFiles = new FileStream[fileCount];
        for (int i = 0; i < fileCount; i++)
        {
            trainFiles[i] = CreateFile(Path.Combine(partFolder, $"train_{i:D3}.bin"));
        }

        FileStream validationFile = CreateFile(Path.Combine(partFolder, ValidationName));

        // Second pass: every position to its file
        var random = new Random(seed);
        long lineIndex = 0;
        long malformed = 0;
        long train = 0;
        long validation = 0;
        foreach (string line in File.ReadLines(dataPath))
        {
            bool isValidation = TrainingData.IsValidationLine(lineIndex);
            lineIndex++;

            if (lineIndex % ProgressLines == 0)
            {
                output($"info string nnuesplit read {lineIndex}");
            }

            if (!TrainingData.TryParseLine(line, out TrainingPosition position))
            {
                malformed++;
                continue;
            }

            if (isValidation)
            {
                Write(validationFile, in position);
                validation++;
            }
            else
            {
                Write(trainFiles[random.Next(fileCount)], in position);
                train++;
            }

        }

        foreach (FileStream file in trainFiles)
        {
            file.Dispose();
        }

        validationFile.Dispose();

        // Only a complete folder gets its real name: the trainer never sees half a data set
        Directory.Move(partFolder, folder);
        output($"info string nnuesplit done, train {train} validation {validation} malformed {malformed} folder {folder}");
    }

    public static string[] TrainPaths(string folder)
    {
        string[] paths = Directory.GetFiles(folder, TrainPattern);
        Array.Sort(paths, StringComparer.Ordinal);   // the same start order on every computer
        return paths;
    }

    public static string ValidationPath(string folder)
    {
        return Path.Combine(folder, ValidationName);
    }

    public static long CountPositions(string path)
    {
        return new FileInfo(path).Length / RecordSize;
    }

    public static FileStream OpenFile(string path)
    {
        return new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1, FileOptions.SequentialScan);
    }

    // Fills the buffer from the file; returns the number of positions read, 0 at the end of the file
    public static int Read(FileStream file, TrainingPosition[] buffer)
    {
        Span<byte> bytes = MemoryMarshal.AsBytes(buffer.AsSpan());
        int read = file.ReadAtLeast(bytes, bytes.Length, throwOnEndOfStream: false);
        return read / RecordSize;
    }

    private static FileStream CreateFile(string path)
    {
        return new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None, WriteBufferSize);
    }

    private static void Write(FileStream file, in TrainingPosition position)
    {
        ReadOnlySpan<TrainingPosition> record = MemoryMarshal.CreateReadOnlySpan(in position, 1);
        file.Write(MemoryMarshal.AsBytes(record));
    }
}
