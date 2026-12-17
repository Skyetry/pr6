using System.IO;
using System.Security.Cryptography;
using OpenCvSharp;
using OpenCvSharp.Dnn;

namespace Practice6.Core;

internal sealed class MobileNet : IDisposable
{
    public const string FileName = "mobilenetv2-features.onnx";
    public const int FeatureCount = 1280;
    public const string CnnEncoder = "mobilenetv2";
    public const string CombinedEncoder = "mobilenetv2-dinov2";
    public const string TunedEncoder = "mobilenetv2-dinov2-tuned";
    public const string ExpandedEncoder = "mobilenetv2-dinov2-expanded";
    public const string ForegroundEncoder = "mobilenetv2-dinov2-foreground";
    public const string HybridEncoder = "mobilenetv2-dinov2-hybrid";
    private const int ImageSize = 224;
    private readonly Net network;
    private readonly DinoNet? dino;
    private readonly ForegroundNet? foreground;

    public MobileNet(string path, string encoder = CnnEncoder)
    {
        if (encoder is not (CnnEncoder or CombinedEncoder or TunedEncoder or ExpandedEncoder or ForegroundEncoder or HybridEncoder))
            throw new InvalidDataException("Этот тип модели не поддерживается.");
        Encoder = encoder;
        using FileStream stream = File.OpenRead(path);
        Fingerprint = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
        stream.Position = 0;
        network = Cv2.Dnn.ReadNetFromONNX(stream, EngineType.OpenCv) ?? throw new InvalidDataException("Не удалось загрузить MobileNetV2.");
        if (encoder != CnnEncoder)
        {
            try
            {
                string directory = Path.GetDirectoryName(Path.GetFullPath(path))!;
                dino = new DinoNet(Path.Combine(directory, encoder switch
                {
                    ExpandedEncoder => "dino-expanded.onnx",
                    TunedEncoder => "dino-tuned.onnx",
                    _ => DinoNet.FileName
                }));
                Fingerprint = $"{Fingerprint}:{dino.Fingerprint}:0.08-0.85-0.07";
                if (encoder is ForegroundEncoder or HybridEncoder)
                {
                    foreground = new ForegroundNet(Path.Combine(directory, ForegroundNet.FileName));
                    Fingerprint = $"{Fingerprint}:{foreground.Fingerprint}:foreground-v2";
                    if (encoder == HybridEncoder) Fingerprint += ":mean-v1";
                }
            }
            catch
            {
                dino?.Dispose();
                network.Dispose();
                throw;
            }
        }
    }

    public string Encoder { get; }
    public string Fingerprint { get; }
    public int Dimensions => dino is null ? FeatureCount : FeatureCount + DinoNet.FeatureCount;

    public static Mat ReadPhoto(string path) => ReadPhoto(path, out _);

    public static Mat ReadPhoto(string path, out byte[] bytes)
    {
        const long maximumFileBytes = 40 * 1024 * 1024;
        if (new FileInfo(path).Length > maximumFileBytes)
            throw new InvalidDataException("Файл больше 40 МБ. Выберите изображение меньшего размера.");

        bytes = File.ReadAllBytes(path);
        return DecodePhoto(bytes);
    }

    public static Mat DecodePhoto(byte[] bytes)
    {
        if (bytes.Length is 0 or > 40 * 1024 * 1024)
            throw new InvalidDataException("Пустое изображение или размер больше 40 МБ.");
        Mat photo = Cv2.ImDecode(bytes, ImreadModes.Color);
        if (!photo.Empty())
            return photo;

        photo.Dispose();
        throw new InvalidDataException("Не удалось прочитать изображение. Проверьте формат и целостность файла.");
    }

    public Mat CropSubject(Mat photo, bool isolate = true)
    {
        using var sample = new Mat();
        double scanScale = Math.Min(1, 480d / Math.Max(photo.Width, photo.Height));
        Cv2.Resize(photo, sample, new Size(
            Math.Max(1, (int)Math.Round(photo.Width * scanScale)),
            Math.Max(1, (int)Math.Round(photo.Height * scanScale))), interpolation: InterpolationFlags.Area);
        return (isolate ? foreground?.Isolate(sample) : null) ?? new Mat(sample, ForegroundBounds(sample));
    }

    public float[] Extract(Mat photo)
    {
        using Mat cropped = CropSubject(photo);
        float[] result = ExtractCrop(cropped);
        if (Encoder != HybridEncoder) return result;
        using Mat original = CropSubject(photo, false);
        float[] context = ExtractCrop(original);
        for (int i = 0; i < result.Length; i++) result[i] += context[i];
        Normalize(result);
        return result;
    }

    private float[] ExtractCrop(Mat cropped)
    {
        using var rotated = new Mat();
        if (cropped.Height > cropped.Width * 1.15)
            Cv2.Rotate(cropped, rotated, RotateFlags.Rotate90Clockwise);

        Mat subject = rotated.Empty() ? cropped : rotated;
        double scale = (double)ImageSize / Math.Max(subject.Width, subject.Height);
        int width = Math.Clamp((int)Math.Round(subject.Width * scale), 1, ImageSize);
        int height = Math.Clamp((int)Math.Round(subject.Height * scale), 1, ImageSize);
        using var prepared = new Mat(new Size(ImageSize, ImageSize), MatType.CV_8UC3, new Scalar(104, 116, 124));
        using var area = new Mat(prepared, new Rect((ImageSize - width) / 2, (ImageSize - height) / 2, width, height));
        Cv2.Resize(subject, area, new Size(width, height), interpolation: scale < 1 ? InterpolationFlags.Area : InterpolationFlags.Linear);

        float[] direct = ExtractView(prepared);
        using var flipped = new Mat();
        Cv2.Flip(prepared, flipped, FlipMode.Y);
        float[] mirror = ExtractView(flipped);

        for (int i = 0; i < direct.Length; i++)
            direct[i] += mirror[i];

        Normalize(direct);
        if (dino is null)
            return direct;

        float[] alternate = dino.ExtractView(prepared);
        float[] alternateMirror = dino.ExtractView(flipped);
        for (int i = 0; i < alternate.Length; i++)
            alternate[i] += alternateMirror[i];
        float[] leading = alternate[..DinoNet.TokenWidth];
        float[] spatial = alternate[DinoNet.TokenWidth..];
        Normalize(leading);
        Normalize(spatial);
        float convolutionScale = MathF.Sqrt(0.08f);
        float leadingScale = MathF.Sqrt(0.85f);
        float spatialScale = MathF.Sqrt(0.07f);
        for (int i = 0; i < direct.Length; i++)
            direct[i] *= convolutionScale;
        for (int i = 0; i < leading.Length; i++)
        {
            leading[i] *= leadingScale;
            spatial[i] *= spatialScale;
        }

        return [.. direct, .. leading, .. spatial];
    }

    private static Rect ForegroundBounds(Mat image)
    {
        int width = image.Width;
        int height = image.Height;
        var full = new Rect(0, 0, width, height);
        int size = Math.Min(width, height) / 12;
        if (size < 3)
            return full;

        Rect[] corners = [new(0, 0, size, size), new(width - size, 0, size, size),
                          new(0, height - size, size, size), new(width - size, height - size, size, size)];
        var means = new Scalar[corners.Length];
        for (int i = 0; i < corners.Length; i++)
        {
            using var corner = new Mat(image, corners[i]);
            Cv2.MeanStdDev(corner, out means[i], out Scalar deviation);
            if (Math.Max(deviation.Val0, Math.Max(deviation.Val1, deviation.Val2)) > 12)
                return full;
        }

        Scalar background = means[0];
        if (means.Any(color => Math.Abs(color.Val0 - background.Val0) > 24 ||
                               Math.Abs(color.Val1 - background.Val1) > 24 ||
                               Math.Abs(color.Val2 - background.Val2) > 24))
            return full;

        using var mask = new Mat();
        Cv2.InRange(image, new Scalar(background.Val0 - 32, background.Val1 - 32, background.Val2 - 32),
            new Scalar(background.Val0 + 32, background.Val1 + 32, background.Val2 + 32), mask);
        Cv2.BitwiseNot(mask, mask);
        using Mat kernel = Cv2.GetStructuringElement(MorphShapes.Rect, new Size(3, 3));
        Cv2.MorphologyEx(mask, mask, MorphTypes.Open, kernel);
        Rect bounds = Cv2.BoundingRect(mask);
        if (bounds.Width < width * 0.25 || bounds.Height < height * 0.12)
            return full;

        int padding = Math.Max(5, Math.Max(bounds.Width, bounds.Height) / 20);
        int left = Math.Max(0, bounds.Left - padding);
        int top = Math.Max(0, bounds.Top - padding);
        return new Rect(left, top, Math.Min(width, bounds.Right + padding) - left,
            Math.Min(height, bounds.Bottom + padding) - top);
    }

    private float[] ExtractView(Mat image)
    {
        using Mat tensor = ImageTensor(image);
        network.SetInput(tensor);
        using Mat output = network.Forward();
        using Mat vector = output.Reshape(1, 1);
        if (!vector.GetArray(out float[] features) || features.Length != FeatureCount)
            throw new InvalidDataException("Сеть вернула признаки неожиданного размера.");

        return features;
    }

    internal static Mat ImageTensor(Mat image, int imageSize = ImageSize)
    {
        using var rgb = new Mat();
        Cv2.CvtColor(image, rgb, ColorConversionCodes.BGR2RGB);
        Mat[] channels = Cv2.Split(rgb);
        using var pixels = new Mat();
        try
        {
            double[] mean = [0.485, 0.456, 0.406];
            double[] std = [0.229, 0.224, 0.225];
            for (int i = 0; i < channels.Length; i++)
                channels[i].ConvertTo(channels[i], MatType.CV_32FC1, 1 / (255 * std[i]), -mean[i] / std[i]);

            Cv2.Merge(channels, pixels);
        }
        finally
        {
            foreach (Mat channel in channels)
                channel.Dispose();
        }

        return Cv2.Dnn.BlobFromImage(pixels, size: new Size(imageSize, imageSize));
    }

    internal static void Normalize(float[] vector)
    {
        double length = Math.Sqrt(vector.Sum(value => (double)value * value));
        if (!double.IsFinite(length) || length < 1e-8)
            throw new InvalidDataException("Сеть не извлекла признаки из этого изображения.");

        for (int i = 0; i < vector.Length; i++)
            vector[i] = (float)(vector[i] / length);
    }

    public void Dispose()
    {
        foreground?.Dispose();
        dino?.Dispose();
        network.Dispose();
    }
}

