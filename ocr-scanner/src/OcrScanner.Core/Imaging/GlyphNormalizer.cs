using System;

namespace OcrScanner.Imaging
{
    /// <summary>
    /// Turns a cropped character into the 28x28 network input, framed the same way as the
    /// EMNIST training data: longest side scaled to 24 px, aspect ratio kept, centred,
    /// ink = 1.0, background = 0.0. Used by both training and recognition so they match.
    /// </summary>
    public static class GlyphNormalizer
    {
        public const int Size = 28;
        public const int Box = 24;

        /// <param name="ink">Ink coverage 0..1, row-major, <paramref name="w"/> x <paramref name="h"/>, tightly cropped.</param>
        public static float[] Normalize(float[] ink, int w, int h)
        {
            var output = new float[Size * Size];
            if (w <= 0 || h <= 0) return output;

            double scale = (double)Box / Math.Max(w, h);
            int nw = Math.Max(1, (int)Math.Round(w * scale));
            int nh = Math.Max(1, (int)Math.Round(h * scale));
            nw = Math.Min(nw, Box);
            nh = Math.Min(nh, Box);

            float[] scaled = Resampler.AreaResize(ink, w, h, nw, nh);

            int ox = (Size - nw) / 2;
            int oy = (Size - nh) / 2;
            for (int y = 0; y < nh; y++)
            {
                Array.Copy(scaled, y * nw, output, (y + oy) * Size + ox, nw);
            }

            // Enlarged glyphs (small print) look blocky; soften them like EMNIST's blur.
            if (scale > 1.5) Resampler.Blur3(output, Size, Size);

            // Contrast stretch so the darkest stroke is 1.0.
            float max = 0;
            for (int i = 0; i < output.Length; i++) if (output[i] > max) max = output[i];
            if (max > 0)
            {
                float k = 1f / max;
                for (int i = 0; i < output.Length; i++) output[i] = Math.Min(1f, output[i] * k);
            }
            return output;
        }

        /// <summary>Crop helper: extract the bounding box of a binary ink mask region as floats.</summary>
        public static float[] CropMask(byte[] mask, int stride, int x0, int y0, int w, int h)
        {
            var r = new float[w * h];
            for (int y = 0; y < h; y++)
            {
                int s = (y0 + y) * stride + x0;
                for (int x = 0; x < w; x++) r[y * w + x] = mask[s + x] != 0 ? 1f : 0f;
            }
            return r;
        }
    }
}
