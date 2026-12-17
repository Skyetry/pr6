using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using OpenCvSharp;

namespace Practice6.Core;

internal static class CommandLine
{
    private static readonly string[] ImageExtensions = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"];
    private static readonly JsonSerializerOptions FeatureJson = new(JsonSerializerDefaults.Web);
    private sealed record PhotoFeatures(string ClassId, string File, float[] Features);

    public static bool IsImage(string path) =>
        ImageExtensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase);

    public static int Run(string[] args)
    {
        string backbone = Path.Combine(AppContext.BaseDirectory, "Models", MobileNet.FileName);
        switch (args)
        {
            case ["--train", var data, var output, var name, var minimum, var confidence, var margin, .. var flags]:
            {
                string[] classFilters = flags.Where(flag => !flag.StartsWith("--", StringComparison.Ordinal)).ToArray();
                if (classFilters.Length > 1 || flags.Length - classFilters.Length > 1 || flags.Except(classFilters).Except(["--ensemble", "--foreground", "--hybrid"]).Any())
                    throw new ArgumentException("Укажите один список классов и при необходимости выберите --ensemble, --foreground или --hybrid.");
                string encoder = flags.Contains("--hybrid") ? MobileNet.HybridEncoder
                    : flags.Contains("--foreground") ? MobileNet.ForegroundEncoder
                    : flags.Contains("--ensemble") ? MobileNet.CombinedEncoder : MobileNet.CnnEncoder;
                using var network = new MobileNet(backbone, encoder);
                Train(network, data, output, name,
                    double.Parse(minimum, CultureInfo.InvariantCulture),
                    double.Parse(confidence, CultureInfo.InvariantCulture),
                    double.Parse(margin, CultureInfo.InvariantCulture), classFilters.SingleOrDefault());
                return 0;
            }
            case [var refit, var source, var destination] when refit is "--refit-240" or "--refit-300":
            {
                var old = Checkpoint.Read(source);
                using var network = new MobileNet(backbone, old.Encoder);
                old.Validate(network);
                if (old.Encoder != MobileNet.CombinedEncoder || old.Classes.Length != 24 ||
                    (refit == "--refit-240" ? old.Classes.Any(c => c.Images.Length != 10)
                                             : old.SampleCount != 300 || old.Classes.Any(c => c.Images.Length < 10)))
                    throw new InvalidDataException("Проверьте размер выборки и наличие всех 24 классов для выбранного режима обучения.");
                var fit = ClassifierTraining.Fit(old.Classes, true, ridge: 0.22);
                var updated = old with {
                    Name = $"{old.SampleCount} фото · повторное обучение", Created = DateTimeOffset.UtcNow,
                    Offset = fit.Offset, KernelWeights = fit.KernelWeights,
                    MinimumSimilarity = .80, MinimumConfidence = .40, MinimumMargin = .06,
                    MinimumBackgroundGap = .015, MinimumWinnerSimilarity = null,
                    ClassThresholds = null, PairClassifier = null, WeightedCubic = false, SecondaryWeights = null
                };
                updated.Validate(network);
                updated.Save(destination);
                return 0;
            }
            case ["--evaluate", var data, var path, .. var options]
                when options.Length == 0 || options is ["--outside-as-unknown"]:
            {
                Checkpoint checkpoint = Checkpoint.Read(path);
                using var network = new MobileNet(backbone, checkpoint.Encoder);
                checkpoint.Validate(network);
                Evaluate(network, checkpoint, data, options.Length > 0);
                return 0;
            }
            case ["--predict", var path, var image]:
            {
                Checkpoint checkpoint = Checkpoint.Read(path);
                using var network = new MobileNet(backbone, checkpoint.Encoder);
                checkpoint.Validate(network);
                using Mat photo = MobileNet.ReadPhoto(image);
                Classification result = checkpoint.Predict(network.Extract(photo));
                Console.WriteLine(result.Accepted ? result.Matches[0].Model.Name : "Класс не определён");
                foreach (Match match in result.Matches.Take(3))
                    Console.WriteLine($"{match.Model.Name}\t{match.Confidence:F4}");
                return 0;
            }
            case ["--export-features", var data, var path, var output]:
            {
                Checkpoint checkpoint = Checkpoint.Read(path);
                using var network = new MobileNet(backbone, checkpoint.Encoder);
                checkpoint.Validate(network);
                using StreamWriter writer = File.CreateText(output);
                foreach (string folder in Directory.EnumerateDirectories(data).Order())
                {
                    string classId = Path.GetFileName(folder);
                    foreach (string photoPath in Images(folder))
                    {
                        using Mat photo = MobileNet.ReadPhoto(photoPath);
                        var sample = new PhotoFeatures(classId, Path.GetFileName(photoPath), network.Extract(photo));
                        writer.WriteLine(JsonSerializer.Serialize(sample, FeatureJson));
                    }
                }
                return 0;
            }
            case ["--prepare-photo", var image, var output]:
            {
                using var network = new MobileNet(backbone, MobileNet.ForegroundEncoder);
                using Mat photo = MobileNet.ReadPhoto(image);
                using Mat subject = network.CropSubject(photo);
                Cv2.ImEncode(".png", subject, out byte[] bytes);
                File.WriteAllBytes(output, bytes);
                return 0;
            }
            default:
                throw new ArgumentException("Команды: --refit-240 или --refit-300 <исходный.json> <новый.json>, --train <папка> <checkpoint.json> <имя> <сходство> <оценка> <отрыв> [классы через запятую] [--ensemble|--foreground|--hybrid], --evaluate <папка> <checkpoint.json> [--outside-as-unknown], --predict <checkpoint.json> <фото>, --export-features <папка> <checkpoint.json> <файл JSONL>, --prepare-photo <фото> <файл PNG>.");
        }
    }

    private static void Train(MobileNet network, string folder, string output, string name,
        double minimum, double confidence, double margin, string? classFilter)
    {
        if (!Directory.Exists(folder))
            throw new DirectoryNotFoundException(folder);
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Укажите название контрольной точки.", nameof(name));
        if (new[] { minimum, confidence, margin }.Any(value => !double.IsFinite(value) || value is < 0 or > 1))
            throw new ArgumentOutOfRangeException(nameof(minimum), "Значения порогов должны быть в диапазоне от 0 до 1.");

        ModelClass[] selection = classFilter is null ? ClassCatalog.All
            : classFilter.Split(',', StringSplitOptions.TrimEntries).Distinct().Select(ClassCatalog.Get).ToArray();
        var groups = new List<ClassReferences>();
        var hashes = new HashSet<string>();
        foreach (ModelClass model in selection)
        {
            string classFolder = Path.Combine(folder, model.Id);
            ReferenceImage[] references = Directory.Exists(classFolder) ? ReadReferences(network, classFolder, hashes) : [];
            if (references.Length == 0 && classFilter is not null)
                throw new InvalidDataException($"Для класса «{model.Name}» нет образцов.");
            if (references.Length == 0)
                continue;

            groups.Add(new ClassReferences(model.Id, references, []));
            Console.WriteLine($"{model.Name}\t{references.Length}");
        }

        if (groups.Count < 2)
            throw new InvalidDataException("Для обучения нужны фотографии хотя бы двух классов.");

        var (offset, classes, kernelWeights) = ClassifierTraining.Fit([.. groups],
            useSquaredKernel: network.Encoder != MobileNet.CnnEncoder);
        string backgroundDirectory = Path.Combine(folder, "_unknown");
        ReferenceImage[] background = Directory.Exists(backgroundDirectory)
            ? ReadReferences(network, backgroundDirectory, hashes)
            : [];
        var checkpoint = new Checkpoint(Checkpoint.CurrentVersion, name, DateTimeOffset.UtcNow,
            network.Fingerprint, minimum, confidence, margin, offset, classes, background, network.Encoder, kernelWeights);
        checkpoint.Save(output);
        Console.WriteLine($"Сохранено {checkpoint.Classes.Length} классов, {checkpoint.SampleCount} фото и {checkpoint.BackgroundCount} образцов вне каталога.");
    }

    private static ReferenceImage[] ReadReferences(MobileNet network, string folder, HashSet<string> hashes)
    {
        var references = new List<ReferenceImage>();
        foreach (string path in Images(folder))
        {
            using (FileStream stream = File.OpenRead(path))
                if (!hashes.Add(Convert.ToHexString(SHA256.HashData(stream))))
                    throw new InvalidDataException($"Повторяющийся файл в обучающей выборке ({path}).");

            using Mat photo = MobileNet.ReadPhoto(path);
            references.Add(new ReferenceImage(Path.GetFileName(path), network.Extract(photo)));
        }

        return [.. references];
    }

    private static void Evaluate(MobileNet network, Checkpoint checkpoint, string folder, bool outsideAsUnknown)
    {
        int known = 0;
        int correctTop1 = 0;
        int correctTop3 = 0;
        int acceptedCorrect = 0;
        int acceptedKnown = 0;
        int unknown = 0;
        int rejectedUnknown = 0;
        Console.WriteLine("class\tfile\ttop1\tscore\tmargin\tsimilarity\taccepted\ttop3\tcloserToBackground\twinnerSimilarity\tbackgroundSimilarity");
        foreach (string classFolder in Directory.EnumerateDirectories(folder).Order())
        {
            string id = Path.GetFileName(classFolder);
            bool isUnknown = id == "_unknown";
            if (!isUnknown && !checkpoint.Classes.Any(group => group.Id == id))
            {
                if (!outsideAsUnknown)
                    throw new InvalidDataException($"Класс {id} отсутствует в контрольной точке.");
                _ = ClassCatalog.Get(id);
                isUnknown = true;
            }

            foreach (string file in Images(classFolder))
            {
                using Mat photo = MobileNet.ReadPhoto(file);
                Classification result = checkpoint.Predict(network.Extract(photo));
                Match best = result.Matches[0];
                double gap = best.Confidence - result.Matches[1].Confidence;
                bool top3 = result.Matches.Take(3).Any(match => match.Model.Id == id);
                Console.WriteLine(FormattableString.Invariant(
                    $"{id}\t{Path.GetFileName(file)}\t{best.Model.Id}\t{best.Confidence:F6}\t{gap:F6}\t{result.ReferenceSimilarity:F6}\t{result.Accepted}\t{top3}\t{result.CloserToBackground}\t{result.WinnerSimilarity:F6}\t{result.BackgroundSimilarity:F6}"));

                if (isUnknown)
                {
                    unknown++;
                    if (!result.Accepted)
                        rejectedUnknown++;
                    continue;
                }

                known++;
                if (best.Model.Id == id)
                {
                    correctTop1++;
                    if (result.Accepted)
                        acceptedCorrect++;
                }

                if (result.Accepted)
                    acceptedKnown++;
                if (top3)
                    correctTop3++;
            }
        }

        Console.WriteLine($"top1={correctTop1}/{known}, top3={correctTop3}/{known}, acceptedCorrect={acceptedCorrect}/{acceptedKnown}, rejectedUnknown={rejectedUnknown}/{unknown}");
    }

    private static IEnumerable<string> Images(string folder) =>
        Directory.EnumerateFiles(folder).Where(IsImage).Order(StringComparer.OrdinalIgnoreCase);
}




