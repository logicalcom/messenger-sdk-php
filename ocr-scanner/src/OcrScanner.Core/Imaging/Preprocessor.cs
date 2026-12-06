using System;
using System.Collections.Generic;

namespace OcrScanner.Imaging
{
    public enum BinarizeMethod
    {
        /// <summary>Pick Otsu for evenly lit scans and Sauvola for photos with shadows.</summary>
        Auto,
        Otsu,
        Sauvola
    }

    public sealed class PreprocessOptions
    {
        public BinarizeMethod Binarize = BinarizeMethod.Auto;
        public bool Deskew = true;
        public bool RemoveLines = true;
        /// <summary>Larger images are shrunk to this many pixels on the longest side.</summary>
        public int MaxSide = 6000;
        /// <summary>When set, the cleaned page with detected lines is saved here as PNG (for troubleshooting).</summary>
        public string DebugFolder;
        /// <summary>Try the page turned 90/180/270 degrees when recognition confidence is low.</summary>
        public bool AutoRotate;
    }

    public sealed class PreprocessResult
    {
        public GrayImage Gray;
        public byte[] Mask; // 1 = ink
        public double SkewDegrees;
        public BinarizeMethod MethodUsed;
        public bool Inverted;
    }

    /// <summary>Gets a page image ready for character segmentation.</summary>
    public static class Preprocessor
    {
        public static PreprocessResult Run(GrayImage input, PreprocessOptions options)
        {
            var result = new PreprocessResult();
            GrayImage gray = input;

            int longest = Math.Max(gray.Width, gray.Height);
            if (longest > options.MaxSide)
            {
                double s = (double)options.MaxSide / longest;
                gray = gray.Resize(Math.Max(1, (int)(gray.Width * s)), Math.Max(1, (int)(gray.Height * s)));
            }

            // White text on a dark background: invert so ink is dark.
            byte[] first = Binarizer.Otsu(gray);
            if (Binarizer.InkRatio(first) > 0.5)
            {
                gray = gray.Clone();
                for (int i = 0; i < gray.Data.Length; i++) gray.Data[i] = (byte)(255 - gray.Data[i]);
                first = Binarizer.Otsu(gray);
                result.Inverted = true;
            }

            if (options.Deskew)
            {
                double angle = EstimateSkew(first, gray.Width, gray.Height);
                if (Math.Abs(angle) >= 0.3)
                {
                    gray = gray.Rotate(-angle);
                    result.SkewDegrees = angle;
                }
            }

            BinarizeMethod method = options.Binarize;
            if (method == BinarizeMethod.Auto) method = IsUnevenlyLit(gray) ? BinarizeMethod.Sauvola : BinarizeMethod.Otsu;
            result.MethodUsed = method;

            byte[] mask;
            if (method == BinarizeMethod.Sauvola)
            {
                int window = Math.Max(25, Math.Min(151, Math.Min(gray.Width, gray.Height) / 20)) | 1;
                mask = Binarizer.Sauvola(gray, window, 0.2);
            }
            else
            {
                mask = Binarizer.Otsu(gray);
            }

            if (options.RemoveLines) RemoveRuledLines(mask, gray.Width, gray.Height);

            result.Gray = gray;
            result.Mask = mask;
            return result;
        }

        /// <summary>
        /// Skew angle (degrees, positive = text runs downhill to the right) from the angle at which
        /// the horizontal projection of ink is most "peaky" (lines of text line up with rows).
        /// </summary>
        public static double EstimateSkew(byte[] mask, int width, int height)
        {
            // Sample ink pixels sparsely for speed.
            int step = Math.Max(1, Math.Max(width, height) / 1200);
            var xs = new List<int>();
            var ys = new List<int>();
            for (int y = 0; y < height; y += step)
                for (int x = 0; x < width; x += step)
                    if (mask[y * width + x] != 0)
                    {
                        xs.Add(x / step);
                        ys.Add(y / step);
                    }
            if (xs.Count < 200) return 0;

            int h = height / step + 1, w = width / step + 1;
            int offset = w + 2;
            var hist = new int[h + 2 * offset + 2];
            double best = double.MinValue, bestAngle = 0;
            for (double a = -8; a <= 8.0001; a += 0.2)
            {
                double rad = a * Math.PI / 180;
                double sin = Math.Sin(rad), cos = Math.Cos(rad);
                Array.Clear(hist, 0, hist.Length);
                for (int i = 0; i < xs.Count; i++)
                {
                    int bin = (int)Math.Round(ys[i] * cos - xs[i] * sin) + offset;
                    if (bin >= 0 && bin < hist.Length) hist[bin]++;
                }
                double score = 0;
                foreach (int v in hist) score += (double)v * v;
                if (score > best)
                {
                    best = score;
                    bestAngle = a;
                }
            }
            return bestAngle;
        }

        /// <summary>True when the paper brightness varies a lot across the page (photos, shadows).</summary>
        private static bool IsUnevenlyLit(GrayImage gray)
        {
            const int grid = 8;
            var backgrounds = new List<double>();
            int bw = gray.Width / grid, bh = gray.Height / grid;
            if (bw < 4 || bh < 4) return false;
            var hist = new int[256];
            for (int gy = 0; gy < grid; gy++)
            {
                for (int gx = 0; gx < grid; gx++)
                {
                    Array.Clear(hist, 0, 256);
                    int n = 0;
                    for (int y = gy * bh; y < (gy + 1) * bh; y += 2)
                        for (int x = gx * bw; x < (gx + 1) * bw; x += 2)
                        {
                            hist[gray.Data[y * gray.Width + x]]++;
                            n++;
                        }
                    // 80th percentile ~ paper brightness in this block.
                    int target = (int)(n * 0.8), acc = 0, v = 0;
                    for (; v < 256; v++)
                    {
                        acc += hist[v];
                        if (acc >= target) break;
                    }
                    backgrounds.Add(v);
                }
            }
            double mean = 0;
            foreach (double b in backgrounds) mean += b;
            mean /= backgrounds.Count;
            double var = 0;
            foreach (double b in backgrounds) var += (b - mean) * (b - mean);
            double std = Math.Sqrt(var / backgrounds.Count);
            return std > 10 || mean < 170;
        }

        /// <summary>
        /// Erases long thin horizontal and vertical lines (ruled paper, form boxes, underlines)
        /// while keeping strokes of characters that cross them.
        /// </summary>
        public static void RemoveRuledLines(byte[] mask, int width, int height)
        {
            RemoveLines(mask, width, height, Math.Max(60, width / 7), true);
            RemoveLines(mask, width, height, Math.Max(60, height / 9), false);
        }

        private static void RemoveLines(byte[] mask, int width, int height, int minLength, bool horizontal)
        {
            int outer = horizontal ? height : width;
            int inner = horizontal ? width : height;
            var lineMask = new byte[mask.Length];
            bool any = false;

            // Mark runs of ink at least minLength long (allowing 2-pixel gaps from scanning noise).
            var lineRows = new bool[outer];
            MarkRuns(mask, lineMask, width, outer, inner, minLength, horizontal, null, lineRows, ref any);
            if (!any) return;

            // Second pass: near the detected lines, also take shorter collinear pieces
            // (lines broken up by JPEG noise or a slight tilt).
            var near = new bool[outer];
            for (int o = 0; o < outer; o++)
            {
                if (!lineRows[o]) continue;
                for (int d = -6; d <= 6; d++) if (o + d >= 0 && o + d < outer) near[o + d] = true;
            }
            MarkRuns(mask, lineMask, width, outer, inner, 8, horizontal, near, null, ref any);

            EraseMarked(mask, lineMask, width, outer, inner, horizontal);
        }

        private static void MarkRuns(byte[] mask, byte[] lineMask, int width, int outer, int inner, int minLength,
                                     bool horizontal, bool[] onlyRows, bool[] foundRows, ref bool any)
        {
            for (int o = 0; o < outer; o++)
            {
                if (onlyRows != null && !onlyRows[o]) continue;
                int runStart = -1, gap = 0;
                for (int i = 0; i <= inner; i++)
                {
                    bool ink = i < inner && mask[Index(o, i, width, horizontal)] != 0;
                    if (ink)
                    {
                        if (runStart < 0) runStart = i;
                        gap = 0;
                    }
                    else if (runStart >= 0)
                    {
                        gap++;
                        if (gap > 2 || i == inner)
                        {
                            int runEnd = i - gap; // last ink position
                            if (runEnd - runStart + 1 >= minLength)
                            {
                                for (int k = runStart; k <= runEnd; k++) lineMask[Index(o, k, width, horizontal)] = 1;
                                any = true;
                                if (foundRows != null) foundRows[o] = true;
                            }
                            runStart = -1;
                            gap = 0;
                        }
                    }
                }
            }
        }

        private static void EraseMarked(byte[] mask, byte[] lineMask, int width, int outer, int inner, bool horizontal)
        {
            // Across the line: find its thickness at each position, erase unless a stroke crosses it.
            for (int i = 0; i < inner; i++)
            {
                int o = 0;
                while (o < outer)
                {
                    if (lineMask[Index(o, i, width, horizontal)] == 0)
                    {
                        o++;
                        continue;
                    }
                    int start = o;
                    while (o < outer && lineMask[Index(o, i, width, horizontal)] != 0) o++;
                    int end = o - 1;
                    if (end - start + 1 > 12) continue; // too thick to be a ruled line: leave it
                    bool before = start - 1 >= 0 && mask[Index(start - 1, i, width, horizontal)] != 0;
                    bool after = end + 1 < outer && mask[Index(end + 1, i, width, horizontal)] != 0;
                    if (before && after) continue; // a character stroke crosses the line here
                    for (int k = start; k <= end; k++) mask[Index(k, i, width, horizontal)] = 0;
                }
            }
        }

        private static int Index(int outer, int inner, int width, bool horizontal)
        {
            return horizontal ? outer * width + inner : inner * width + outer;
        }
    }
}
