using System.IO;
using OpenCvSharp;

namespace Practice6.Core;

internal static class ClassifierTraining
{
    public static (float[] Offset, ClassReferences[] Classes, double[][]? KernelWeights) Fit(
        ClassReferences[] classes, bool useSquaredKernel, double? ridge = null)
    {
        var labeled = classes.SelectMany((group, label) =>
            group.Images.Select(image => (image.Features, Label: label))).ToArray();
        int samples = labeled.Length;
        int dimensions = labeled[0].Features.Length;
        var offset = new float[dimensions];
        float[][] vectors;
        if (useSquaredKernel)
        {
            vectors = labeled.Select(sample => sample.Features).ToArray();
        }
        else
        {
            foreach (var sample in labeled)
            {
                for (int feature = 0; feature < offset.Length; feature++)
                    offset[feature] += sample.Features[feature] / (2 * samples);
            }
            vectors = labeled.Select(sample => Checkpoint.Center(sample.Features, offset)).ToArray();
        }

        using var kernel = new Mat(samples, samples, MatType.CV_64FC1);
        using var targets = new Mat(samples, classes.Length, MatType.CV_64FC1, Scalar.All(0));
        using var coefficients = new Mat();
        // The system is solved in sample space, independent of the number of input features.
        for (int row = 0; row < samples; row++)
        {
            targets.Set(row, labeled[row].Label, 1d);
            for (int col = 0; col <= row; col++)
            {
                double cell = Checkpoint.Dot(vectors[row], vectors[col]);
                if (useSquaredKernel)
                    cell *= cell;
                if (row == col)
                {
                    double regularization = useSquaredKernel ? (ridge ?? 0.22 * classes[labeled[row].Label].Images.Length) : 0.01;
                    cell += regularization;
                }
                kernel.Set(row, col, cell);
                kernel.Set(col, row, cell);
            }
        }

        if (!Cv2.Solve(kernel, targets, coefficients, DecompTypes.Cholesky))
            throw new InvalidDataException("Не удалось обучить классификатор на этих примерах.");

        if (useSquaredKernel)
        {
            double[][] weights = Enumerable.Range(0, classes.Length).Select(label =>
                Enumerable.Range(0, samples).Select(row => coefficients.At<double>(row, label)).ToArray()).ToArray();
            return (offset, classes, weights);
        }

        for (int label = 0; label < classes.Length; label++)
        {
            var weights = new float[dimensions];
            for (int row = 0; row < samples; row++)
            {
                float coefficient = (float)coefficients.At<double>(row, label);
                for (int feature = 0; feature < weights.Length; feature++)
                    weights[feature] += coefficient * vectors[row][feature];
            }

            classes[label] = classes[label] with { Weights = weights };
        }

        return (offset, classes, null);
    }
}
