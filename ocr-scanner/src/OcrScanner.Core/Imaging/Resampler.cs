using System;

namespace OcrScanner.Imaging
{
    /// <summary>Image resampling helpers working on float planes.</summary>
    public static class Resampler
    {
        /// <summary>
        /// Separable area-averaging resize: every destination pixel is the exact average of the
        /// source area it covers. Works for shrinking and enlarging.
        /// </summary>
        public static float[] AreaResize(float[] src, int sw, int sh, int dw, int dh)
        {
            var tmp = new float[dw * sh];
            ResizeAxis(src, sw, sh, tmp, dw, true);
            var dst = new float[dw * dh];
            ResizeAxis(tmp, dw, sh, dst, dh, false);
            return dst;
        }

        private static void ResizeAxis(float[] src, int w, int h, float[] dst, int newLen, bool horizontal)
        {
            int oldLen = horizontal ? w : h;
            int lines = horizontal ? h : w;
            int dstW = horizontal ? newLen : w;
            double scale = (double)oldLen / newLen;

            for (int d = 0; d < newLen; d++)
            {
                double start = d * scale, end = (d + 1) * scale;
                int s0 = (int)Math.Floor(start);
                int s1 = Math.Min(oldLen - 1, (int)Math.Ceiling(end) - 1);
                for (int line = 0; line < lines; line++)
                {
                    double sum = 0, wsum = 0;
                    for (int s = s0; s <= s1; s++)
                    {
                        double weight = Math.Min(end, s + 1) - Math.Max(start, s);
                        if (weight <= 0) continue;
                        int idx = horizontal ? line * w + s : s * w + line;
                        sum += src[idx] * weight;
                        wsum += weight;
                    }
                    int di = horizontal ? line * dstW + d : d * dstW + line;
                    dst[di] = wsum > 0 ? (float)(sum / wsum) : 0f;
                }
            }
        }

        /// <summary>3x3 [1 2 1] blur, in place.</summary>
        public static void Blur3(float[] img, int w, int h)
        {
            var tmp = new float[img.Length];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float l = x > 0 ? img[y * w + x - 1] : 0;
                    float r = x < w - 1 ? img[y * w + x + 1] : 0;
                    tmp[y * w + x] = (l + 2 * img[y * w + x] + r) * 0.25f;
                }
            }
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float u = y > 0 ? tmp[(y - 1) * w + x] : 0;
                    float d = y < h - 1 ? tmp[(y + 1) * w + x] : 0;
                    img[y * w + x] = (u + 2 * tmp[y * w + x] + d) * 0.25f;
                }
            }
        }
    }
}
