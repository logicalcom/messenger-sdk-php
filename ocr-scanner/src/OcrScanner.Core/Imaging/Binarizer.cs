using System;

namespace OcrScanner.Imaging
{
    /// <summary>Converts greyscale to a binary ink mask (1 = ink, 0 = paper).</summary>
    public static class Binarizer
    {
        /// <summary>Global Otsu threshold. Best for clean scans with even lighting.</summary>
        public static byte[] Otsu(GrayImage img)
        {
            int t = OtsuThreshold(img.Data);
            var mask = new byte[img.Data.Length];
            for (int i = 0; i < mask.Length; i++) mask[i] = img.Data[i] <= t ? (byte)1 : (byte)0;
            return mask;
        }

        public static int OtsuThreshold(byte[] data)
        {
            var hist = new long[256];
            foreach (byte b in data) hist[b]++;
            long total = data.Length;
            double sumAll = 0;
            for (int i = 0; i < 256; i++) sumAll += i * (double)hist[i];

            double sumB = 0, best = -1;
            long wB = 0;
            int threshold = 127;
            for (int t = 0; t < 256; t++)
            {
                wB += hist[t];
                if (wB == 0) continue;
                long wF = total - wB;
                if (wF == 0) break;
                sumB += t * (double)hist[t];
                double mB = sumB / wB;
                double mF = (sumAll - sumB) / wF;
                double between = (double)wB * wF * (mB - mF) * (mB - mF);
                if (between > best)
                {
                    best = between;
                    threshold = t;
                }
            }
            return threshold;
        }

        /// <summary>
        /// Sauvola adaptive threshold: T = mean * (1 + k * (std / R - 1)) over a local window.
        /// Copes with shadows and uneven lighting in photographs of paper.
        /// </summary>
        /// <param name="window">Window side in pixels; about 2-3x the stroke height works well.</param>
        public static byte[] Sauvola(GrayImage img, int window, double k = 0.2, double r = 128)
        {
            int w = img.Width, h = img.Height;
            // Integral images of value and value^2 (one extra row/column of zeros).
            var sum = new long[(w + 1) * (h + 1)];
            var sq = new long[(w + 1) * (h + 1)];
            var data = img.Data;
            for (int y = 0; y < h; y++)
            {
                long rowSum = 0, rowSq = 0;
                int src = y * w, i = (y + 1) * (w + 1) + 1;
                for (int x = 0; x < w; x++, i++)
                {
                    int v = data[src + x];
                    rowSum += v;
                    rowSq += v * v;
                    sum[i] = sum[i - (w + 1)] + rowSum;
                    sq[i] = sq[i - (w + 1)] + rowSq;
                }
            }

            int half = Math.Max(1, window / 2);
            var mask = new byte[w * h];
            System.Threading.Tasks.Parallel.For(0, h, y =>
            {
                int y0 = Math.Max(0, y - half), y1 = Math.Min(h, y + half + 1);
                for (int x = 0; x < w; x++)
                {
                    int x0 = Math.Max(0, x - half), x1 = Math.Min(w, x + half + 1);
                    double n = (double)(x1 - x0) * (y1 - y0);
                    int a = y0 * (w + 1) + x0, b = y0 * (w + 1) + x1, c = y1 * (w + 1) + x0, d = y1 * (w + 1) + x1;
                    double s = sum[d] - sum[b] - sum[c] + sum[a];
                    double s2 = sq[d] - sq[b] - sq[c] + sq[a];
                    double mean = s / n;
                    double var = Math.Max(0, s2 / n - mean * mean);
                    double t = mean * (1 + k * (Math.Sqrt(var) / r - 1));
                    mask[y * w + x] = data[y * w + x] <= t ? (byte)1 : (byte)0;
                }
            });
            return mask;
        }

        /// <summary>Fraction of pixels that are ink.</summary>
        public static double InkRatio(byte[] mask)
        {
            long n = 0;
            foreach (byte b in mask) n += b;
            return mask.Length == 0 ? 0 : (double)n / mask.Length;
        }
    }
}
