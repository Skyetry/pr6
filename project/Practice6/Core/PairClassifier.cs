namespace Practice6.Core;

internal sealed record PairClassifier(
    string FirstClass,
    string SecondClass,
    double[] ComponentScales,
    double[] Coefficients,
    double Intercept,
    int KernelPower,
    double Strength,
    double EvidenceScale)
{
    public bool IsValid(ClassReferences[] classes)
    {
        ClassReferences? first = classes.FirstOrDefault(group => group.Id == FirstClass);
        ClassReferences? second = classes.FirstOrDefault(group => group.Id == SecondClass);
        return first is not null && second is not null && FirstClass != SecondClass &&
               ComponentScales is { Length: 3 } &&
               ComponentScales.All(scale => double.IsFinite(scale) && scale is >= 0 and <= 20) &&
               Coefficients is not null && Coefficients.Length == first.Images.Length + second.Images.Length &&
               Coefficients.All(double.IsFinite) && double.IsFinite(Intercept) &&
               KernelPower is 1 or 2 && double.IsFinite(Strength) && Strength is >= 0 and <= 1 &&
               double.IsFinite(EvidenceScale) && EvidenceScale is > 0 and <= 16;
    }

    public void UpdatePair(float[] features, ClassReferences[] classes, double[] logits,
        double temperature, double[] exponentials)
    {
        int first = Array.FindIndex(classes, group => group.Id == FirstClass);
        int second = Array.FindIndex(classes, group => group.Id == SecondClass);
        double mass = exponentials[first] + exponentials[second];
        if (mass < exponentials.Max())
            return;

        double evidence = Intercept;
        int index = 0;
        foreach (ReferenceImage reference in classes[first].Images.Concat(classes[second].Images))
        {
            double similarity = Similarity(features, reference.Features);
            double kernel = KernelPower == 2 ? similarity * similarity : similarity;
            evidence += Coefficients[index++] * kernel;
        }

        double originalDifference = (logits[first] - logits[second]) / temperature;
        double difference = (1 - Strength) * originalDifference + Strength * EvidenceScale * evidence;
        double firstShare = 1 / (1 + Math.Exp(-difference));
        exponentials[first] = mass * firstShare;
        exponentials[second] = mass * (1 - firstShare);
    }

    private double Similarity(float[] first, float[] second)
    {
        int cnnEnd = MobileNet.FeatureCount;
        int globalEnd = cnnEnd + DinoNet.TokenWidth;
        return ComponentScales[0] * Dot(0, cnnEnd) +
               ComponentScales[1] * Dot(cnnEnd, globalEnd) +
               ComponentScales[2] * Dot(globalEnd, first.Length);

        double Dot(int start, int end)
        {
            double value = 0;
            for (int i = start; i < end; i++)
                value += (double)first[i] * second[i];
            return value;
        }
    }
}
