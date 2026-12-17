using System.Globalization;
using System.Windows;
using Practice6.Core;

namespace Practice6;

public partial class ModelWindow : Window
{
    private sealed record ClassRow(string Name, string Origin, string State);

    internal ModelWindow(Checkpoint? checkpoint, bool backboneLoaded)
    {
        InitializeComponent();
        bool combined = checkpoint?.Encoder is MobileNet.CombinedEncoder or MobileNet.TunedEncoder or MobileNet.ExpandedEncoder or MobileNet.ForegroundEncoder or MobileNet.HybridEncoder;
        if (combined)
            EncoderName.Text = "MobileNetV2 + DINOv2";
        LoadedCheckpoint.Text = checkpoint is null ? "Чекпоинт не выбран" : checkpoint.Name;
        string architecture = !backboneLoaded ? "Файл нейросети ещё не загружен." : combined
            ? "Свёрточная сеть MobileNetV2 и визуальный трансформер DINOv2. Вход 224 × 224, 2048 признаков."
            : "Свёрточная сеть MobileNetV2. Вход 224 × 224, 1280 признаков.";
        ModelDescription.Text = architecture;
        if (checkpoint?.Encoder is MobileNet.TunedEncoder or MobileNet.ExpandedEncoder)
            ModelDescription.Text += "\nВсе 12 блоков DINOv2 дообучены на фотографиях из каталога.";
        if (checkpoint?.RadialGamma != null)
            ModelDescription.Text += "\nКлассификатор сочетает радиальное и квадратичное ядра. При обучении радиальной части учитываются примеры вне каталога.";
        else if (checkpoint?.SecondaryWeights != null)
            ModelDescription.Text += "\nПрограмма усредняет оценки двух классификаторов перед проверкой порогов.";
        if (checkpoint?.Encoder == MobileNet.HybridEncoder)
            ModelDescription.Text += "\nПризнаки исходного кадра и объекта, выделенного U²-NetP, усредняются.";
        else if (checkpoint?.Encoder == MobileNet.ForegroundEncoder)
            ModelDescription.Text += "\nПеред извлечением признаков U²-NetP выделяет передний план.";
        if (checkpoint is not null)
        {
            CultureInfo russian = CultureInfo.GetCultureInfo("ru-RU");
            string gap = (checkpoint.MinimumMargin * 100).ToString("0.#", russian);
            ModelDescription.Text +=
                $"\nЧекпоинт от {checkpoint.Created.ToLocalTime():dd.MM.yyyy}. Классов {checkpoint.Classes.Length} из {ClassCatalog.All.Length}, фото {checkpoint.SampleCount}, примеров вне каталога {checkpoint.BackgroundCount}." +
                $"\nСходство с каталогом от {checkpoint.MinimumSimilarity.ToString("P0", russian)}. Оценка лидера от {checkpoint.MinimumConfidence.ToString("P0", russian)}. Отрыв от второго места от {gap} п. п.";
            if (checkpoint.MinimumWinnerSimilarity is double minimum)
                ModelDescription.Text += $"\nСходство с образцами лидера от {minimum.ToString("P1", russian)}.";
            if (checkpoint.ExpandedThresholds)
                ModelDescription.Text += "\nПри оценке ниже 44% нужны сходство от 94%, оценка от 20%, отрыв от второго места от 15 п. п. и перевес над примерами вне каталога более 2,5 п. п.";
            if (checkpoint.CloseReferenceRule)
                ModelDescription.Text += "\nПри сходстве с лидером от 92% допустима оценка от 30%, если отрыв составляет хотя бы 8 п. п.";
            if (checkpoint.AdaptiveThresholds && checkpoint.MinimumWinnerSimilarity > .80)
                ModelDescription.Text += "\nПри оценке от 75% достаточно сходства с лидером 80%.";
            if (checkpoint.BackgroundCount > 0)
            {
                string backgroundGap = (checkpoint.MinimumBackgroundGap * 100).ToString("0.#", russian);
                ModelDescription.Text += $" Перевес сходства над примерами вне каталога более {backgroundGap} п. п.";
            }
            if (checkpoint.ClassThresholds is { Count: > 0 })
            {
                string names = string.Join(", ", checkpoint.ClassThresholds.Keys.Select(id => ClassCatalog.Get(id).Name));
                ModelDescription.Text += $"\nОтдельные пороги применяются к классам {names}.";
            }
            if (checkpoint.PairClassifier is { } pair)
            {
                string first = ClassCatalog.Get(pair.FirstClass).Name;
                string second = ClassCatalog.Get(pair.SecondClass).Name;
                ModelDescription.Text += $"\nОтдельный классификатор уточняет оценки {first} и {second}.";
            }
        }

        var counts = checkpoint?.Classes.ToDictionary(group => group.Id, group => group.Images.Length)
            ?? new Dictionary<string, int>();
        Classes.ItemsSource = ClassCatalog.All.Select(model =>
            new ClassRow(model.Name, model.Origin,
                counts.TryGetValue(model.Id, out int count) ? $"{count} фото" : "Нет образцов"))
            .ToArray();
    }
}


