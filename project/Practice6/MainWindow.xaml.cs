using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;
using OpenCvSharp;
using Practice6.Core;

namespace Practice6;

public partial class MainWindow : System.Windows.Window
{
    private static readonly string ModelsDirectory = Path.Combine(AppContext.BaseDirectory, "Models");
    private static readonly string BackbonePath = Path.Combine(ModelsDirectory, MobileNet.FileName);
    private MobileNet? network;
    private Checkpoint? checkpoint;
    private float[]? currentFeatures;
    private float[]? fullPhotoFeatures;
    private string? photoPath;
    private byte[]? photoBytes;
    private PhotoRegion? currentRegion;
    private System.Windows.Point? dragStart;
    private bool selectingRegion;
    private bool busy;
    private string[] siblings = [];
    private int photoIndex = -1;
    private string? answer;
    private Classification? lastResult;
    private static readonly Dictionary<string,string> AnswerKey = LoadAnswers();

    private static Dictionary<string,string> LoadAnswers()
    {
        var result = new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            foreach (string line in File.ReadLines(Path.Combine(AppContext.BaseDirectory, "answers.tsv")))
            {
                string[] cells = line.Split('\t');
                if (cells.Length == 2 && (cells[1] == "_unknown" || ClassCatalog.All.Any(c => c.Id == cells[1])))
                    result[cells[0]] = cells[1];
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        return result;
    }

    private void RevealAnswer(object sender, RoutedEventArgs e)
    {
        if (busy || answer is null || lastResult is null || currentRegion.HasValue) return;
        bool outside = answer == "_unknown";
        string expected = outside ? "Вне каталога" : ClassCatalog.Get(answer).Name;
        string verdict = lastResult.Accepted
            ? lastResult.Matches[0].Model.Id == answer ? "Верно" : "Ошибка"
            : outside ? "Верный отказ" : "Отказ";
        bool trainingExample = checkpoint?.Encoder == MobileNet.ExpandedEncoder && photoBytes is not null &&
            ExpandedTraining.Contains(Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(photoBytes)));
        Status.Text = $"{verdict} · По источнику — {expected}" + (trainingExample ? " · Обучающее фото" : "");
    }

    private static readonly HashSet<string> ExpandedTraining = LoadTrainingHashes();

    private static HashSet<string> LoadTrainingHashes()
    {
        var hashes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            foreach (var line in File.ReadLines(Path.Combine(AppContext.BaseDirectory, "training-443.txt")))
                hashes.Add(line.Trim());
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        return hashes;
    }

    private static string[] Neighbours(string path)
    {
        try
        {
            return Directory.EnumerateFiles(Path.GetDirectoryName(Path.GetFullPath(path))!)
                .Where(CommandLine.IsImage)
                .OrderBy(f => int.TryParse(Path.GetFileNameWithoutExtension(f), out int number) ? number : int.MaxValue)
                .ThenBy(f => f, StringComparer.OrdinalIgnoreCase).ToArray();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return [path]; }
    }

    private void UpdateNavigation()
    {
        PreviousButton.IsEnabled = !busy && photoIndex > 0;
        NextButton.IsEnabled = !busy && photoIndex >= 0 && photoIndex + 1 < siblings.Length;
        PhotoNumber.Text = photoIndex < 0 ? "—" : $"{photoIndex + 1} / {siblings.Length}";
        RevealButton.Visibility = answer != null && !currentRegion.HasValue && lastResult != null
            ? Visibility.Visible : Visibility.Collapsed;
        RevealButton.IsEnabled = !busy;
    }

    private async Task Step(int delta)
    {
        int next = photoIndex + delta;
        if (photoIndex < 0 || next < 0 || next >= siblings.Length) return;
        await LoadPhoto(siblings[next]);
    }

    private async void PreviousPhoto(object sender, RoutedEventArgs e) => await RunWork(() => Step(-1));
    private async void NextPhoto(object sender, RoutedEventArgs e) => await RunWork(() => Step(1));

    public MainWindow() => InitializeComponent();

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        int dark = 1;
        _ = DwmSetWindowAttribute(new WindowInteropHelper(this).Handle, 20, ref dark, sizeof(int));
    }

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(nint window, int attribute, ref int value, int size);

    private async void InitializeModel(object sender, RoutedEventArgs e)
    {
        await RunWork(async () =>
        {
            string defaultCheckpoint = Path.Combine(ModelsDirectory, "control-324.json");
            if (!File.Exists(defaultCheckpoint))
                defaultCheckpoint = Path.Combine(ModelsDirectory, "checked-309.json");
            if (!File.Exists(defaultCheckpoint))
                defaultCheckpoint = Path.Combine(ModelsDirectory, "blend-309.json");
            if (!File.Exists(defaultCheckpoint))
                defaultCheckpoint = Path.Combine(ModelsDirectory, "thresholds-300.json");
            if (!File.Exists(defaultCheckpoint))
                defaultCheckpoint = Path.Combine(ModelsDirectory, "refit-300.json");
            if (!File.Exists(defaultCheckpoint))
                defaultCheckpoint = Path.Combine(ModelsDirectory, "refit-240.json");
            if (!File.Exists(defaultCheckpoint))
                defaultCheckpoint = Path.Combine(ModelsDirectory, "ensemble-240.json");
            if (!File.Exists(defaultCheckpoint))
                defaultCheckpoint = Path.Combine(ModelsDirectory, "base.json");
            if (File.Exists(defaultCheckpoint))
            {
                await LoadCheckpoint(defaultCheckpoint);
                return;
            }

            network = await Task.Run(() => new MobileNet(BackbonePath));
            Status.Text = "MobileNetV2 загружена. Откройте чекпоинт для распознавания.";
        });
    }

    private void ChooseCheckpoint(object sender, RoutedEventArgs e)
    {
        var menu = new ContextMenu { PlacementTarget = ChooseCheckpointButton,
            Placement = System.Windows.Controls.Primitives.PlacementMode.Bottom };
        foreach (var (file, title) in new[] {
            ("control-324.json", "Основная · 324 фото"),
            ("adaptive-443.json", "DINOv2 · 443 фото · новые пороги"),
            ("expanded-443.json", "DINOv2 · 443 фото · прежние пороги"),
            ("tuned-325.json", "DINOv2 после обучения · 325 фото"),
            ("close-353.json", "Радиальное ядро · 353 фото · новые пороги"),
            ("radial-353.json", "Радиальное ядро · 353 фото · прежние пороги"),
            ("checked-309.json", "Прежняя основная · 309 фото"),
            ("refresh.json", "Первое обучение · 324 фото"),
            ("blend-309.json", "Прежние пороги · 309 фото"),
            ("thresholds-300.json", "Сравнение · 300 фото"),
            ("refit-300.json", "Прежние пороги · 300 фото"),
            ("refit-240.json", "Строгая · 240 фото"),
            ("ensemble-240.json", "Прежняя · 240 фото"),
            ("foreground-240.json", "240 фото · удаление фона"),
            ("base.json", "Прежняя · 87 фото"),
            ("learned-pair.json", "Расширенная · АК-103 и АК-105"),
            ("foreground.json", "Удаление фона"),
            ("foreground-strict.json", "Удаление фона · строгий режим"),
            ("hybrid.json", "Исходное фото + объект") })
        {
            string path = Path.Combine(ModelsDirectory, file);
            var item = new MenuItem { Header = title, IsEnabled = File.Exists(path) };
            item.Click += async (_, _) => await RunWork(() => LoadCheckpoint(path));
            menu.Items.Add(item);
        }
        menu.Items.Add(new Separator());
        var browse = new MenuItem { Header = "Открыть чекпоинт из файла…" };
        browse.Click += BrowseCheckpoint;
        menu.Items.Add(browse);
        menu.IsOpen = true;
    }

    private async void BrowseCheckpoint(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog
        {
            Title = "Открыть чекпоинт",
            Filter = "Чекпоинты (*.json)|*.json",
            InitialDirectory = ModelsDirectory
        };
        if (dialog.ShowDialog(this) == true)
            await RunWork(() => LoadCheckpoint(dialog.FileName));
    }

    private async Task LoadCheckpoint(string path)
    {
        byte[]? source = photoBytes;
        PhotoRegion? region = currentRegion;
        MobileNet? previous = network;
        var (loaded, replacement, all, selected) = await Task.Run(() =>
        {
            Checkpoint candidate = Checkpoint.Read(path);
            MobileNet? next = previous?.Encoder == candidate.Encoder ? null : new MobileNet(BackbonePath, candidate.Encoder);
            try
            {
                candidate.Validate(next ?? previous!);
                if (next is null || source is null)
                    return (candidate, next, (float[]?)null, (float[]?)null);

                using Mat image = MobileNet.DecodePhoto(source);
                float[] whole = next.Extract(image);
                if (region is not { } area)
                    return (candidate, next, whole, whole);

                using var crop = new Mat(image, area.ToPixels(image.Width, image.Height));
                return (candidate, next, whole, next.Extract(crop));
            }
            catch
            {
                next?.Dispose();
                throw;
            }
        });
        if (replacement is not null)
        {
            network = replacement;
            previous?.Dispose();
            fullPhotoFeatures = all;
            currentFeatures = selected;
        }

        checkpoint = loaded;
        ModelStatus.Text = $"{loaded.Name}\n{loaded.SampleCount} фото · {loaded.Classes.Length} из {ClassCatalog.All.Length} классов\nВне каталога · {loaded.BackgroundCount} фото";
        if (currentFeatures is not null)
            ApplyResult(loaded.Predict(currentFeatures));
        Status.Text = "Модель готова к работе";
    }

    private string TestDirectory => Path.Combine(AppContext.BaseDirectory,
        checkpoint?.ExpandedThresholds == true ? "Проверка порогов 443" :
        checkpoint?.Encoder == MobileNet.ExpandedEncoder ? "Проверка 443" : "Проверка");

    private void OpenTestFolder(object sender, RoutedEventArgs e)
    {
        try
        {
            if (!Directory.Exists(TestDirectory))
            {
                Status.Text = "Рядом с программой отсутствует папка «Проверка».";
                return;
            }
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(TestDirectory) { UseShellExecute = true });
        }
        catch (System.ComponentModel.Win32Exception error) { Status.Text = error.Message; }
    }

    private async void ChoosePhoto(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog
        {
            Title = "Открыть изображение",
            InitialDirectory = photoPath is null && Directory.Exists(TestDirectory) ? TestDirectory : Path.GetDirectoryName(photoPath) ?? "",
            Filter = "Изображения (*.jpg;*.jpeg;*.png;*.webp;*.bmp;*.tif;*.tiff)|*.jpg;*.jpeg;*.png;*.webp;*.bmp;*.tif;*.tiff|Все файлы|*.*"
        };
        if (dialog.ShowDialog(this) == true)
            await RunWork(() => LoadPhoto(dialog.FileName));
    }

    private void PreviewPhotoDrag(object sender, DragEventArgs e)
    {
        e.Effects = !busy && e.Data.GetData(DataFormats.FileDrop) is string[] { Length: 1 } paths
            && CommandLine.IsImage(paths[0]) ? DragDropEffects.Copy : DragDropEffects.None;
        e.Handled = true;
    }

    private async void DropPhoto(object sender, DragEventArgs e)
    {
        if (!busy && e.Data.GetData(DataFormats.FileDrop) is string[] { Length: 1 } paths
            && CommandLine.IsImage(paths[0]))
            await RunWork(() => LoadPhoto(paths[0]));
    }

    private Task PastePhoto()
    {
        if (Clipboard.ContainsFileDropList() && Clipboard.GetFileDropList() is { Count: > 0 } files && files[0] is string file)
            return LoadPhoto(file);
        if (Clipboard.GetData("PNG") is MemoryStream png && png.Length > 0)
            return LoadImage(null, png.ToArray());
        if (Clipboard.GetImage() is BitmapSource image)
            return LoadBitmap(image);
        Status.Text = "Скопируйте изображение или файл с фотографией.";
        return Task.CompletedTask;
    }

    private Task LoadBitmap(BitmapSource image)
    {
        using var buffer = new MemoryStream();
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(image));
        encoder.Save(buffer);
        return LoadImage(null, buffer.ToArray());
    }

    private Task LoadPhoto(string path) => LoadImage(path, null);

    private async Task LoadImage(string? path, byte[]? pasted)
    {
        Status.Text = "Обработка изображения…";
        Checkpoint? active = checkpoint;
        MobileNet? backbone = network;
        var result = await Task.Run(() =>
        {
            byte[] bytes;
            using Mat image = pasted is null
                ? MobileNet.ReadPhoto(path!, out bytes)
                : MobileNet.DecodePhoto(bytes = pasted);
            float[]? features = backbone?.Extract(image);
            Classification? prediction = features is not null ? active?.Predict(features) : null;
            string digest = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes));
            var files = path is null ? Array.Empty<string>() : Neighbours(path);
            int index = path is null ? -1 : Array.FindIndex(files, f => string.Equals(f, Path.GetFullPath(path), StringComparison.OrdinalIgnoreCase));
            return (preview: PreviewImage(image), features, prediction, image.Width, image.Height, files, index, digest, bytes);
        });

        currentFeatures = result.features;
        fullPhotoFeatures = result.features;
        photoPath = path;
        photoBytes = result.bytes;
        siblings = result.files;
        photoIndex = result.index;
        answer = AnswerKey.GetValueOrDefault(result.digest);
        currentRegion = null;
        SetSelectingRegion(false);
        Photo.Source = result.preview;
        EmptyPhoto.Visibility = Visibility.Collapsed;
        PhotoFile.Text = $"{Path.GetFileName(path) ?? "Из буфера обмена"}  ·  {result.Width} × {result.Height}";
        PhotoFile.ToolTip = path;
        ApplyResult(result.prediction);
        Status.Text = "Изображение обработано";
    }

    private void ToggleCrop(object sender, RoutedEventArgs e)
    {
        SetSelectingRegion(!selectingRegion);
        Status.Text = selectingRegion ? "Обведите объект прямоугольником на фото." : "Выделение отменено";
    }

    private async void HandleEscape(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.V && Keyboard.Modifiers == ModifierKeys.Control)
        {
            e.Handled = true;
            if (!e.IsRepeat) await RunWork(PastePhoto);
            return;
        }
        if (!selectingRegion && !busy && Keyboard.Modifiers == ModifierKeys.None &&
            (e.Key == Key.Left && PreviousButton.IsEnabled || e.Key == Key.Right && NextButton.IsEnabled))
        {
            e.Handled = true;
            await RunWork(() => Step(e.Key == Key.Left ? -1 : 1));
            return;
        }
        if (e.Key != Key.Escape || !selectingRegion)
            return;

        SetSelectingRegion(false);
        Status.Text = "Выделение отменено";
        e.Handled = true;
    }

    private void SetSelectingRegion(bool active)
    {
        selectingRegion = active;
        CropButton.Content = active ? "Отмена" : "Выделить объект";
        PhotoSurface.Cursor = active ? Cursors.Cross : null;
        dragStart = null;
        if (PhotoSurface.IsMouseCaptured)
            PhotoSurface.ReleaseMouseCapture();
        ShowCropOutline();
    }

    private void StartCrop(object sender, MouseButtonEventArgs e)
    {
        System.Windows.Point point = e.GetPosition(PhotoSurface);
        if (!selectingRegion || busy || !ImageBounds().Contains(point))
            return;

        dragStart = point;
        PhotoSurface.CaptureMouse();
        e.Handled = true;
    }

    private void MoveCrop(object sender, MouseEventArgs e)
    {
        if (dragStart is { } start)
        {
            System.Windows.Point end = ClampToPhoto(e.GetPosition(PhotoSurface));
            DrawOutline(new System.Windows.Rect(start, end));
        }
    }

    private async void FinishCrop(object sender, MouseButtonEventArgs e)
    {
        if (dragStart is not { } start)
            return;

        var selection = new System.Windows.Rect(start, ClampToPhoto(e.GetPosition(PhotoSurface)));
        dragStart = null;
        PhotoSurface.ReleaseMouseCapture();
        e.Handled = true;
        if (selection.Width < 12 || selection.Height < 12)
        {
            ShowCropOutline();
            return;
        }

        System.Windows.Rect displayed = ImageBounds();
        var region = new PhotoRegion(
            (selection.Left - displayed.Left) / displayed.Width,
            (selection.Top - displayed.Top) / displayed.Height,
            (selection.Right - displayed.Left) / displayed.Width,
            (selection.Bottom - displayed.Top) / displayed.Height);
        SetSelectingRegion(false);
        await RunWork(() => AnalyzeRegion(region));
    }

    private void CancelDrag(object sender, MouseEventArgs e)
    {
        dragStart = null;
        ShowCropOutline();
    }

    private void ResizeCrop(object sender, SizeChangedEventArgs e) => ShowCropOutline();

    private async Task AnalyzeRegion(PhotoRegion region)
    {
        if (photoBytes is not { } bytes || network is not { } backbone)
            return;

        Status.Text = "Обработка выделенной области…";
        float[] features = await Task.Run(() =>
        {
            using Mat image = MobileNet.DecodePhoto(bytes);
            using var crop = new Mat(image, region.ToPixels(image.Width, image.Height));
            return backbone.Extract(crop);
        });
        currentRegion = region;
        currentFeatures = features;
        ApplyResult(checkpoint?.Predict(features));
        ShowCropOutline();
        Status.Text = "Выделенная область обработана";
    }

    private void ResetCrop(object sender, RoutedEventArgs e)
    {
        currentRegion = null;
        SetSelectingRegion(false);
        currentFeatures = fullPhotoFeatures;
        ApplyResult(currentFeatures is null ? null : checkpoint?.Predict(currentFeatures));
        UpdateCropButtons();
        Status.Text = "Показан результат для всего фото";
    }

    private System.Windows.Rect ImageBounds()
    {
        if (Photo.Source is not BitmapSource bitmap)
            return System.Windows.Rect.Empty;

        double scale = Math.Min(PhotoSurface.ActualWidth / bitmap.PixelWidth, PhotoSurface.ActualHeight / bitmap.PixelHeight);
        double width = bitmap.PixelWidth * scale;
        double height = bitmap.PixelHeight * scale;
        return new System.Windows.Rect(
            (PhotoSurface.ActualWidth - width) / 2, (PhotoSurface.ActualHeight - height) / 2, width, height);
    }

    private System.Windows.Point ClampToPhoto(System.Windows.Point point)
    {
        System.Windows.Rect displayed = ImageBounds();
        return new System.Windows.Point(Math.Clamp(point.X, displayed.Left, displayed.Right),
            Math.Clamp(point.Y, displayed.Top, displayed.Bottom));
    }

    private void ShowCropOutline()
    {
        System.Windows.Rect displayed = ImageBounds();
        if (currentRegion is not { } region || displayed.IsEmpty)
        {
            CropOutline.Visibility = Visibility.Collapsed;
            return;
        }

        DrawOutline(new System.Windows.Rect(
            displayed.Left + region.Left * displayed.Width, displayed.Top + region.Top * displayed.Height,
            (region.Right - region.Left) * displayed.Width, (region.Bottom - region.Top) * displayed.Height));
    }

    private void DrawOutline(System.Windows.Rect rectangle)
    {
        Canvas.SetLeft(CropOutline, rectangle.Left);
        Canvas.SetTop(CropOutline, rectangle.Top);
        CropOutline.Width = rectangle.Width;
        CropOutline.Height = rectangle.Height;
        CropOutline.Visibility = Visibility.Visible;
    }

    private static BitmapImage PreviewImage(Mat image)
    {
        using var smaller = new Mat();
        double scale = 1500d / Math.Max(image.Width, image.Height);
        if (scale < 1)
            Cv2.Resize(image, smaller, new OpenCvSharp.Size(
                Math.Max(1, (int)Math.Round(image.Width * scale)), Math.Max(1, (int)Math.Round(image.Height * scale))),
                interpolation: InterpolationFlags.Area);
        Cv2.ImEncode(".png", scale < 1 ? smaller : image, out byte[] bytes);
        using var stream = new MemoryStream(bytes);
        var bitmap = new BitmapImage();
        bitmap.BeginInit();
        bitmap.CacheOption = BitmapCacheOption.OnLoad;
        bitmap.StreamSource = stream;
        bitmap.EndInit();
        bitmap.Freeze();
        return bitmap;
    }

    private void ApplyResult(Classification? result)
    {
        lastResult = result;
        UpdateNavigation();
        Ranking.ItemsSource = result?.Matches.Take(5).ToArray();
        BestModel.Text = result switch
        {
            { Accepted: true } => result.Matches[0].Model.Name,
            { Accepted: false } => "Класс не определён",
            _ => "Модель не выбрана"
        };
        BestModel.Foreground = (Brush)FindResource(result?.Accepted == false ? "Caution" : "Accent");
        ResultNote.Text = result switch
        {
            { Accepted: true } => "Оценки ближайших классов",
            { Accepted: false } when checkpoint is not null => DescribeRejection(result, checkpoint),
            _ => "Откройте чекпоинт, чтобы обработать фото."
        };
    }

    private static string DescribeRejection(Classification result, Checkpoint model)
    {
        CultureInfo russian = CultureInfo.GetCultureInfo("ru-RU");
        var reasons = new List<string>();
        double score = result.Matches[0].Confidence;
        double gap = score - result.Matches[1].Confidence;
        DecisionThresholds thresholds = model.ResolveThresholds(result.Matches[0], result.WinnerSimilarity);
        if (score < thresholds.MinimumConfidence)
            reasons.Add($"Оценка лидера {score.ToString("P1", russian)}. Нужно {thresholds.MinimumConfidence.ToString("P1", russian)}.");
        if (gap < thresholds.MinimumMargin)
            reasons.Add($"Отрыв от второго места {(gap * 100).ToString("F1", russian)} п. п. Нужно {(thresholds.MinimumMargin * 100).ToString("F1", russian)} п. п.");
        if (result.ReferenceSimilarity < model.MinimumSimilarity)
            reasons.Add("Фото слабо похоже на образцы каталога.");
        else if (thresholds.MinimumWinnerSimilarity is double minimum && result.WinnerSimilarity < minimum)
            reasons.Add("Фото слабо похоже на образцы класса-лидера.");
        if (result.CloserToBackground)
            reasons.Add("Фото слишком близко к примерам вне каталога.");
        return string.Join(Environment.NewLine, reasons);
    }

    private void ShowModelDetails(object sender, RoutedEventArgs e) =>
        new ModelWindow(checkpoint, network is not null) { Owner = this }.ShowDialog();

    private async Task RunWork(Func<Task> work)
    {
        if (busy)
            return;

        busy = true;
        Status.ToolTip = null;
        OpenPhotoButton.IsEnabled = false;
        ChooseCheckpointButton.IsEnabled = false;
        UpdateCropButtons();
        try
        {
            await work();
        }
        catch (Exception error)
        {
            Status.Text = error is OpenCVException ? "Ошибка обработки в OpenCV. Проверьте изображение или файл модели." : error.Message;
            Status.ToolTip = error.Message;
        }
        finally
        {
            busy = false;
            OpenPhotoButton.IsEnabled = true;
            ChooseCheckpointButton.IsEnabled = true;
            UpdateCropButtons();
        }
    }

    private void UpdateCropButtons()
    {
        UpdateNavigation();
        CropButton.Visibility = photoBytes is null ? Visibility.Collapsed : Visibility.Visible;
        CropButton.IsEnabled = !busy && network is not null;
        ResetCropButton.Visibility = currentRegion.HasValue ? Visibility.Visible : Visibility.Collapsed;
        ResetCropButton.IsEnabled = !busy;
    }

    protected override void OnClosed(EventArgs e)
    {
        if (!busy)
            network?.Dispose();
        base.OnClosed(e);
    }
}








