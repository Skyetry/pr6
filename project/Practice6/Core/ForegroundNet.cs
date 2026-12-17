using System.IO;
using System.Security.Cryptography;
using OpenCvSharp;
using OpenCvSharp.Dnn;

namespace Practice6.Core;

internal sealed class ForegroundNet : IDisposable
{
    public const string FileName = "u2netp.onnx";
    private const int InputSize = 320;
    internal static readonly Scalar BackgroundColor = new(104, 116, 124);
    private readonly Net network;

    public ForegroundNet(string path)
    {
        using FileStream stream = File.OpenRead(path);
        Fingerprint = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
        stream.Position = 0;
        network = Cv2.Dnn.ReadNetFromONNX(stream, EngineType.OpenCv)
            ?? throw new InvalidDataException("Не удалось загрузить модель удаления фона.");
    }

    public string Fingerprint { get; }

    public Mat? Isolate(Mat photo)
    {
        using var resized = new Mat();
        Cv2.Resize(photo, resized, new Size(InputSize, InputSize), interpolation: InterpolationFlags.Linear);
        using Mat tensor = MobileNet.ImageTensor(resized, InputSize);
        network.SetInput(tensor);
        using Mat output = network.Forward("1959");
        using Mat probability = output.Reshape(1, InputSize);
        if (probability.Cols != InputSize)
            throw new InvalidDataException("Модель удаления фона вернула маску неожиданного размера.");

        Cv2.MinMaxLoc(probability, out _, out double peak);
        if (!double.IsFinite(peak) || peak < 0.60)
            return null;

        using var scaled = new Mat();
        Cv2.Resize(probability, scaled, photo.Size(), interpolation: InterpolationFlags.Linear);
        using var thresholded = new Mat();
        Cv2.Threshold(scaled, thresholded, peak * 0.42, 255, ThresholdTypes.Binary);
        using var mask = new Mat();
        thresholded.ConvertTo(mask, MatType.CV_8UC1);
        Cv2.FindContours(mask, out Point[][] contours, out _, RetrievalModes.External, ContourApproximationModes.ApproxSimple);
        Point[]? largest = contours.MaxBy(contour => Cv2.ContourArea(contour));
        if (largest is null || Cv2.ContourArea(largest) < 0.025 * photo.Width * photo.Height)
            return null;

        Rect bounds = Cv2.BoundingRect(largest);
        if (Math.Max(bounds.Width, bounds.Height) < 0.30 * Math.Max(photo.Width, photo.Height))
            return null;

        using var envelope = new Mat(photo.Size(), MatType.CV_8UC1, Scalar.All(0));
        Cv2.DrawContours(envelope, [largest], -1, Scalar.All(255), -1);
        Cv2.BitwiseAnd(mask, envelope, mask);

        int padding = Math.Max(5, Math.Max(bounds.Width, bounds.Height) / 18);
        int left = Math.Max(0, bounds.Left - padding);
        int top = Math.Max(0, bounds.Top - padding);
        var region = new Rect(left, top, Math.Min(photo.Width, bounds.Right + padding) - left,
            Math.Min(photo.Height, bounds.Bottom + padding) - top);
        using var source = new Mat(photo, region);
        using var selected = new Mat(mask, region);
        var foreground = new Mat(region.Size, MatType.CV_8UC3, BackgroundColor);
        try
        {
            source.CopyTo(foreground, selected);
            return foreground;
        }
        catch
        {
            foreground.Dispose();
            throw;
        }
    }

    public void Dispose() => network.Dispose();
}
