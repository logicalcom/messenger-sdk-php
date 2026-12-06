using System;
using System.Collections.Generic;
using OcrScanner.Imaging;
using OcrScanner.NeuralNet;

namespace OcrScanner.Recognition
{
    /// <summary>
    /// Turns a piece of a page (one line or word) into the input of <see cref="LineNet"/>:
    /// ink strength 0..1, scaled so the ink is <see cref="InkHeight"/> pixels high, with a small
    /// margin, padded to a multiple of the network's column width.
    ///
    /// Training and recognition both go through here, so the network always sees lines prepared
    /// the same way.
    /// </summary>
    public static class LineImage
    {
        public const int InkHeight = 28;
        public const int SideMargin = 4;

        /// <summary>Network input plus the mapping back to page pixels.</summary>
        public sealed class Prepared
        {
            public float[] Pixels;   // LineNet.InputHeight x Width
            public int Width;
            /// <summary>Page x of network input column 0, and page pixels per input pixel.</summary>
            public double PageLeft, PageScale;
        }

        /// <summary>
        /// Ink strength of a rectangle of the page, keeping only pixels that belong to the given
        /// components (and one pixel around them), so neighbouring lines that poke into the
        /// rectangle are left out. Uses the grey levels, so faint and anti-aliased strokes keep
        /// their shape rather than the hard black-and-white of the mask.
        /// </summary>
        public static float[] InkFromPage(GrayImage gray, ComponentMap map, HashSet<int> ids, int left, int top, int width, int height)
        {
            var ink = new float[width * height];
            var keep = new bool[width * height];
            int W = map.Width, H = map.Height;

            // Mark pixels of the wanted components, grown by one pixel.
            for (int y = 0; y < height; y++)
            {
                int sy = top + y;
                if (sy < 0 || sy >= H) continue;
                for (int x = 0; x < width; x++)
                {
                    int sx = left + x;
                    if (sx < 0 || sx >= W) continue;
                    int lab = map.Labels[sy * W + sx];
                    if (lab == 0 || !ids.Contains(lab)) continue;
                    for (int dy = -1; dy <= 1; dy++)
                    {
                        int yy = y + dy;
                        if (yy < 0 || yy >= height) continue;
                        for (int dx = -1; dx <= 1; dx++)
                        {
                            int xx = x + dx;
                            if (xx >= 0 && xx < width) keep[yy * width + xx] = true;
                        }
                    }
                }
            }

            // Paper and ink grey levels in this rectangle.
            var paper = new List<byte>();
            var inkLevels = new List<byte>();
            for (int y = 0; y < height; y++)
            {
                int sy = top + y;
                if (sy < 0 || sy >= H) continue;
                for (int x = 0; x < width; x++)
                {
                    int sx = left + x;
                    if (sx < 0 || sx >= W) continue;
                    byte g = gray.Data[sy * W + sx];
                    if (map.Labels[sy * W + sx] != 0) inkLevels.Add(g);
                    else if (!keep[y * width + x]) paper.Add(g);
                }
            }
            double paperLevel = paper.Count > 0 ? Percentile(paper, 0.5) : 255;
            double inkLevel = inkLevels.Count > 0 ? Percentile(inkLevels, 0.3) : 0;
            double range = Math.Max(24, paperLevel - inkLevel);

            for (int y = 0; y < height; y++)
            {
                int sy = top + y;
                if (sy < 0 || sy >= H) continue;
                for (int x = 0; x < width; x++)
                {
                    if (!keep[y * width + x]) continue;
                    int sx = left + x;
                    if (sx < 0 || sx >= W) continue;
                    double v = (paperLevel - gray.Data[sy * W + sx]) / range;
                    ink[y * width + x] = v <= 0 ? 0f : v >= 1 ? 1f : (float)v;
                }
            }
            return ink;
        }

        private static double Percentile(List<byte> values, double q)
        {
            var hist = new int[256];
            foreach (byte b in values) hist[b]++;
            int target = (int)(q * (values.Count - 1)), acc = 0;
            for (int i = 0; i < 256; i++)
            {
                acc += hist[i];
                if (acc > target) return i;
            }
            return 255;
        }

        /// <summary>
        /// Scales an ink image (1 = ink) of <paramref name="w"/> x <paramref name="h"/> into network
        /// input. <paramref name="pageLeft"/> is the page x of the ink image's column 0.
        /// Returns null if there is no ink.
        /// </summary>
        public static Prepared Prepare(float[] ink, int w, int h, int downsample, double pageLeft = 0)
        {
            // Ink bounding box (ignore faint specks).
            int x0 = w, x1 = -1, y0 = h, y1 = -1;
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    if (ink[y * w + x] < 0.25f) continue;
                    if (x < x0) x0 = x;
                    if (x > x1) x1 = x;
                    if (y < y0) y0 = y;
                    if (y > y1) y1 = y;
                }
            }
            if (x1 < 0) return null;
            int bw = x1 - x0 + 1, bh = y1 - y0 + 1;

            double scale = (double)InkHeight / bh;              // network pixels per page pixel
            int sw = Math.Max(1, (int)Math.Round(bw * scale));
            var crop = new float[bw * bh];
            for (int y = 0; y < bh; y++) Array.Copy(ink, (y0 + y) * w + x0, crop, y * bw, bw);
            float[] scaled = Resampler.AreaResize(crop, bw, bh, sw, InkHeight);

            int width = sw + 2 * SideMargin;
            width = (width + downsample - 1) / downsample * downsample;
            var pixels = new float[LineNet.InputHeight * width];
            int top = (LineNet.InputHeight - InkHeight) / 2;
            for (int y = 0; y < InkHeight; y++) Array.Copy(scaled, y * sw, pixels, (top + y) * width + SideMargin, sw);

            return new Prepared
            {
                Pixels = pixels,
                Width = width,
                PageScale = 1.0 / scale,
                PageLeft = pageLeft + x0 - SideMargin / scale
            };
        }
    }
}
