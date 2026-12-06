using System;

namespace OcrScanner.Trainer
{
    /// <summary>Random small distortions of a 28x28 sample so the network generalises to new writers.</summary>
    internal static class Augmenter
    {
        public static void Apply(float[] src, float[] dst, Random rng)
        {
            double angle = (rng.NextDouble() * 2 - 1) * 10 * Math.PI / 180;  // +-10 degrees
            double scale = 0.88 + rng.NextDouble() * 0.2;                     // 0.88 .. 1.08
            double shear = (rng.NextDouble() * 2 - 1) * 0.2;                  // slant
            double sx = scale * (0.9 + rng.NextDouble() * 0.2);              // aspect change
            double sy = scale;
            double tx = (rng.NextDouble() * 2 - 1) * 1.5;
            double ty = (rng.NextDouble() * 2 - 1) * 1.5;

            // Forward matrix M = R * Shear * S; we need the inverse to sample the source.
            double cos = Math.Cos(angle), sin = Math.Sin(angle);
            double a = cos * sx, b = cos * shear * sy - sin * sy;
            double c = sin * sx, d = sin * shear * sy + cos * sy;
            double det = a * d - b * c;
            double ia = d / det, ib = -b / det, ic = -c / det, id = a / det;

            const double centre = 13.5;
            for (int y = 0; y < 28; y++)
            {
                for (int x = 0; x < 28; x++)
                {
                    double ox = x - centre - tx, oy = y - centre - ty;
                    double px = ia * ox + ib * oy + centre;
                    double py = ic * ox + id * oy + centre;
                    dst[y * 28 + x] = Sample(src, px, py);
                }
            }

            // Occasionally thin or thicken strokes.
            double r = rng.NextDouble();
            if (r < 0.12) Morph(dst, true);
            else if (r < 0.2) Morph(dst, false);
        }

        private static float Sample(float[] img, double x, double y)
        {
            int x0 = (int)Math.Floor(x), y0 = (int)Math.Floor(y);
            double fx = x - x0, fy = y - y0;
            return (float)(Get(img, x0, y0) * (1 - fx) * (1 - fy) + Get(img, x0 + 1, y0) * fx * (1 - fy)
                         + Get(img, x0, y0 + 1) * (1 - fx) * fy + Get(img, x0 + 1, y0 + 1) * fx * fy);
        }

        private static float Get(float[] img, int x, int y)
        {
            return x < 0 || y < 0 || x >= 28 || y >= 28 ? 0f : img[y * 28 + x];
        }

        private static void Morph(float[] img, bool dilate)
        {
            var tmp = (float[])img.Clone();
            for (int y = 0; y < 28; y++)
            {
                for (int x = 0; x < 28; x++)
                {
                    float v = tmp[y * 28 + x];
                    float n = Math.Max(Math.Max(Get(tmp, x - 1, y), Get(tmp, x + 1, y)), Math.Max(Get(tmp, x, y - 1), Get(tmp, x, y + 1)));
                    float m = Math.Min(Math.Min(Get(tmp, x - 1, y), Get(tmp, x + 1, y)), Math.Min(Get(tmp, x, y - 1), Get(tmp, x, y + 1)));
                    img[y * 28 + x] = dilate ? Math.Max(v, n * 0.7f) : Math.Min(v, m + 0.3f);
                }
            }
        }
    }
}
