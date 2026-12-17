using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Practice6.Core;

internal sealed record ReferenceImage(string FileName, float[] Features);
internal sealed record ClassReferences(string Id, ReferenceImage[] Images, float[] Weights);
internal sealed record Match(ModelClass Model, double Confidence)
{
    public string Percent => Confidence.ToString("P0", System.Globalization.CultureInfo.GetCultureInfo("ru-RU"));
}

internal sealed record Classification(
    Match[] Matches, bool Accepted, double ReferenceSimilarity,
    double WinnerSimilarity, double BackgroundSimilarity, bool CloserToBackground);

internal sealed record DecisionThresholds(
    double MinimumConfidence,
    double MinimumMargin,
    double? MinimumWinnerSimilarity,
    double MinimumBackgroundGap,
    double? MaximumBackgroundSimilarity = null)
{
    public bool IsValid() =>
        new[] { MinimumConfidence, MinimumMargin, MinimumWinnerSimilarity ?? 0,
                MinimumBackgroundGap, MaximumBackgroundSimilarity ?? 0 }
            .All(threshold => double.IsFinite(threshold) && threshold is >= 0 and <= 1);
}

internal sealed record Checkpoint(
    int Version,
    string Name,
    DateTimeOffset Created,
    string BackboneSha256,
    double MinimumSimilarity,
    double MinimumConfidence,
    double MinimumMargin,
    float[] Offset,
    ClassReferences[] Classes,
    ReferenceImage[]? Background = null,
    string Encoder = MobileNet.CnnEncoder,
    double[][]? KernelWeights = null,
    double? MinimumWinnerSimilarity = null,
    double MinimumBackgroundGap = 0.015,
    Dictionary<string, DecisionThresholds>? ClassThresholds = null,
    PairClassifier? PairClassifier = null,
    bool WeightedCubic = false,
    double[][]? SecondaryWeights = null,
    bool AdaptiveThresholds = false,
    double? RadialGamma = null,
    bool CloseReferenceRule = false,
    bool ExpandedThresholds = false)
{
    public const int CurrentVersion = 2;
    private static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = false,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
    };

    [JsonIgnore]
    public int SampleCount => Classes.Sum(group => group.Images.Length);

    [JsonIgnore]
    public int BackgroundCount => Background?.Length ?? 0;

    private DecisionThresholds DefaultThresholds =>
        new(MinimumConfidence, MinimumMargin, MinimumWinnerSimilarity, MinimumBackgroundGap);

    public DecisionThresholds ThresholdsFor(string classId) =>
        ClassThresholds?.GetValueOrDefault(classId) ?? DefaultThresholds;

    public DecisionThresholds ResolveThresholds(Match leader, double winnerSimilarity)
    {
        var limits = ThresholdsFor(leader.Model.Id);
        // Keep all original confirmations. Extra confirmations require a clearer background gap.
        if (ExpandedThresholds && leader.Confidence < limits.MinimumConfidence && winnerSimilarity >= .94)
            return limits with { MinimumConfidence = .20, MinimumMargin = .15, MinimumBackgroundGap = .025 };
        if (CloseReferenceRule && winnerSimilarity >= .92 && leader.Confidence < limits.MinimumConfidence)
            limits = limits with { MinimumConfidence = .30, MinimumMargin = Math.Max(.08, limits.MinimumMargin) };
        if (!AdaptiveThresholds) return limits;

        // Keep the margin and background checks even for high scores.
        if (leader.Confidence >= .75 && limits.MinimumWinnerSimilarity is double minimum)
            limits = limits with { MinimumWinnerSimilarity = Math.Min(minimum, .80) };
        return limits;
    }

    public static Checkpoint Read(string path)
    {
        using FileStream stream = File.OpenRead(path);
        return JsonSerializer.Deserialize<Checkpoint>(stream, Options)
            ?? throw new InvalidDataException("Файл контрольной точки пуст.");
    }

    public void Save(string path)
    {
        string absolutePath = Path.GetFullPath(path);
        Directory.CreateDirectory(Path.GetDirectoryName(absolutePath)!);
        string temporaryPath = absolutePath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (FileStream stream = File.Create(temporaryPath))
                JsonSerializer.Serialize(stream, this, Options);
            File.Move(temporaryPath, absolutePath, overwrite: true);
        }
        finally
        {
            File.Delete(temporaryPath);
        }
    }

    public Classification Predict(float[] features)
    {
        double[] logits = Scores(features);
        double maximum = logits.Max();
        double temperature = KernelWeights is null ? 0.12 : 0.09;
        double[] exponentials = logits.Select(logit => Math.Exp((logit - maximum) / temperature)).ToArray();
        PairClassifier?.UpdatePair(features, Classes, logits, temperature, exponentials);
        double sum = exponentials.Sum();
        Match[] ranking = Classes
            .Select((group, i) => new Match(ClassCatalog.Get(group.Id), exponentials[i] / sum))
            .OrderByDescending(match => match.Confidence)
            .ToArray();
        double[] similarities = Classes
            .Select(group => group.Images.Max(image => Similarity(features, image.Features)))
            .ToArray();
        double referenceSimilarity = similarities.Max();
        int winner = Array.FindIndex(Classes, group => group.Id == ranking[0].Model.Id);
        double winnerSimilarity = similarities[winner];
        double backgroundSimilarity = Background is { Length: > 0 }
            ? Background.Max(image => Similarity(features, image.Features))
            : double.NegativeInfinity;
        DecisionThresholds thresholds = ResolveThresholds(ranking[0], winnerSimilarity);
        bool closerToBackground = backgroundSimilarity >= referenceSimilarity - thresholds.MinimumBackgroundGap ||
            (thresholds.MaximumBackgroundSimilarity is double maximumBackground &&
             backgroundSimilarity >= maximumBackground);
        bool accepted = !closerToBackground && referenceSimilarity >= MinimumSimilarity &&
                        (thresholds.MinimumWinnerSimilarity is null || winnerSimilarity >= thresholds.MinimumWinnerSimilarity) &&
                        ranking[0].Confidence >= thresholds.MinimumConfidence &&
                        ranking[0].Confidence - ranking[1].Confidence >= thresholds.MinimumMargin;
        return new Classification(ranking, accepted, referenceSimilarity, winnerSimilarity,
            backgroundSimilarity, closerToBackground);
    }

    private double Similarity(float[] a, float[] b)
    {
        if (!WeightedCubic) return Dot(a, b);
        // Undo the stored squared block weights and apply the fitted weights.
        const int boundary = MobileNet.FeatureCount + DinoNet.TokenWidth;
        return (.03 / .08) * Block(0, MobileNet.FeatureCount)
             + (.94 / .85) * Block(MobileNet.FeatureCount, boundary)
             + (.03 / .07) * Block(boundary, a.Length);

        double Block(int from, int to)
        {
            double sum = 0;
            for (int i = from; i < to; i++) sum += (double)a[i] * b[i];
            return sum;
        }
    }

    private double[] Scores(float[] features)
    {
        if (KernelWeights is null)
        {
            float[] centered = Center(features, Offset);
            return Classes.Select(group => Dot(centered, group.Weights)).ToArray();
        }

        var support = Basis();
        if (RadialGamma.HasValue && Background is not null)
            support = support.Concat(Background.Select(image => image.Features));
        double[] similarities = support
            .Select(reference =>
            {
                double value = Similarity(reference, features);
                if (RadialGamma is double gamma)
                    return Math.Exp(gamma * (value - 1));
                return WeightedCubic ? value * value * value : value * value;
            })
            .ToArray();
        double[]? secondary = SecondaryWeights is null ? null :
            Basis().Select(reference => { double value = Dot(reference, features); return value * value; }).ToArray();
        return KernelWeights.Select((row, label) =>
        {
            double score = 0;
            for (int i = 0; i < row.Length; i++)
                score += row[i] * similarities[i];
            if (secondary is null) return score;
            double other = 0;
            for (int i = 0; i < secondary.Length; i++)
                other += SecondaryWeights![label][i] * secondary[i];
            return (score + other) / 2;
        }).ToArray();
    }

    private IEnumerable<float[]> Basis() =>
        Classes.SelectMany(group => group.Images.Select(image => image.Features));

    public static float[] Center(float[] features, float[] offset)
    {
        var centered = new float[features.Length];
        for (int i = 0; i < features.Length; i++)
            centered[i] = features[i] - offset[i];
        double scale = 1 / Math.Max(1e-8, Math.Sqrt(Dot(centered, centered)));
        for (int i = 0; i < centered.Length; i++)
            centered[i] = (float)(centered[i] * scale);
        return centered;
    }

    public static double Dot(float[] first, float[] second)
    {
        double sum = 0;
        for (int i = 0; i < first.Length; i++)
            sum += (double)first[i] * second[i];
        return sum;
    }

    public void Validate(MobileNet network)
    {
        if (Version != CurrentVersion || string.IsNullOrWhiteSpace(Name))
            throw new InvalidDataException("Неподдерживаемый формат контрольной точки.");
        if (Encoder != network.Encoder || !string.Equals(BackboneSha256, network.Fingerprint, StringComparison.Ordinal))
            throw new InvalidDataException("Контрольная точка создана для другой версии сети.");
        if (SecondaryWeights != null && (!WeightedCubic || SecondaryWeights.Length != Classes.Length ||
            SecondaryWeights.Any(row => row is null || row.Length != SampleCount || !row.All(double.IsFinite))))
            throw new InvalidDataException("Некорректные веса второй модели.");
        if (WeightedCubic && (Encoder is not (MobileNet.CombinedEncoder or MobileNet.TunedEncoder or MobileNet.ExpandedEncoder) || KernelWeights is null))
            throw new InvalidDataException("Для взвешенной модели нужны объединённые признаки и веса классификатора.");
        int dimensions = network.Dimensions;
        if (!double.IsFinite(MinimumSimilarity) || MinimumSimilarity is < 0 or > 1 ||
            !DefaultThresholds.IsValid() ||
            Classes is null || Classes.Length < 2 || !IsVector(Offset, dimensions))
            throw new InvalidDataException("Проверьте пороги и список классов контрольной точки.");

        var ids = new HashSet<string>();
        foreach (ClassReferences group in Classes)
        {
            if (group is null || !ids.Add(group.Id) || group.Images is null || group.Images.Length == 0 ||
                (KernelWeights is null && !IsVector(group.Weights, dimensions)))
                throw new InvalidDataException("В контрольной точке есть пустые или повторяющиеся классы.");
            _ = ClassCatalog.Get(group.Id);
            ValidateReferences(group.Images, dimensions);
        }

        if (ClassThresholds is not null &&
            ClassThresholds.Any(entry => !ids.Contains(entry.Key) || entry.Value is null || !entry.Value.IsValid()))
            throw new InvalidDataException("Проверьте значения отдельных порогов классов контрольной точки.");

        if (Background is not null)
            ValidateReferences(Background, dimensions);
        if (PairClassifier is not null &&
            (Encoder != MobileNet.CombinedEncoder || !PairClassifier.IsValid(Classes)))
            throw new InvalidDataException("Некорректные веса классификатора пары классов.");
        if (KernelWeights is not null)
        {
            if (RadialGamma is double gamma && (!double.IsFinite(gamma) || gamma <= 0 || gamma > 100 || !WeightedCubic))
                throw new InvalidDataException("Проверьте параметры радиального ядра.");
            int count = Basis().Count() + (RadialGamma.HasValue ? BackgroundCount : 0);
            if (KernelWeights.Length != Classes.Length || KernelWeights.Any(row =>
                    row is null || row.Length != count || !row.All(double.IsFinite)))
                throw new InvalidDataException("Некорректные веса классификатора.");
        }
    }

    private static void ValidateReferences(IEnumerable<ReferenceImage> images, int dimensions)
    {
        foreach (ReferenceImage image in images)
        {
            if (!IsUnitVector(image?.Features, dimensions))
                throw new InvalidDataException("В контрольной точке есть некорректный вектор признаков.");
        }
    }

    private static bool IsUnitVector(float[]? vector, int dimensions) =>
        IsVector(vector, dimensions) && Math.Abs(Dot(vector!, vector!) - 1) <= 0.01;

    private static bool IsVector(float[]? vector, int dimensions) =>
        vector is not null && vector.Length == dimensions && vector.All(float.IsFinite);
}


