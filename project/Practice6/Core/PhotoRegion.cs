namespace Practice6.Core;

internal readonly record struct PhotoRegion(double Left, double Top, double Right, double Bottom)
{
    public OpenCvSharp.Rect ToPixels(int width, int height)
    {
        int left = Math.Clamp((int)Math.Floor(Left * width), 0, width - 1);
        int top = Math.Clamp((int)Math.Floor(Top * height), 0, height - 1);
        int right = Math.Clamp((int)Math.Ceiling(Right * width), left + 1, width);
        int bottom = Math.Clamp((int)Math.Ceiling(Bottom * height), top + 1, height);
        return new OpenCvSharp.Rect(left, top, right - left, bottom - top);
    }
}
