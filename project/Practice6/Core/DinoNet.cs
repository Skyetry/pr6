using System.IO;
using System.Security.Cryptography;
using OpenCvSharp;
using OpenCvSharp.Dnn;

namespace Practice6.Core;

internal sealed class DinoNet : IDisposable
{
    public const string FileName = "dinov2-small.onnx";
    public const int TokenWidth = 384;
    public const int FeatureCount = 2 * TokenWidth;
    private readonly Net network;

    public DinoNet(string path)
    {
        using FileStream stream = File.OpenRead(path);
        Fingerprint = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
        stream.Position = 0;
        network = Cv2.Dnn.ReadNetFromONNX(stream, EngineType.OpenCv)
            ?? throw new InvalidDataException("Не удалось загрузить DINOv2.");
    }

    public string Fingerprint { get; }

    public float[] ExtractView(Mat image)
    {
        using Mat tensor = MobileNet.ImageTensor(image);
        network.SetInput(tensor);
        using Mat output = network.Forward();
        using Mat tokens = output.Reshape(1, 257);
        if (!tokens.GetArray(out float[] values) || values.Length != 257 * TokenWidth)
            throw new InvalidDataException("DINOv2 вернула признаки неожиданного размера.");

        var classificationToken = new float[TokenWidth];
        Array.Copy(values, classificationToken, TokenWidth);
        MobileNet.Normalize(classificationToken);
        var patchMean = new float[TokenWidth];
        for (int position = TokenWidth; position < values.Length; position += TokenWidth)
        {
            double normSquared = 0;
            for (int i = 0; i < TokenWidth; i++)
                normSquared += (double)values[position + i] * values[position + i];
            double norm = Math.Max(1e-8, Math.Sqrt(normSquared));
            for (int i = 0; i < TokenWidth; i++)
                patchMean[i] += (float)(values[position + i] / norm);
        }

        MobileNet.Normalize(patchMean);
        return [.. classificationToken, .. patchMean];
    }

    public void Dispose() => network.Dispose();
}
