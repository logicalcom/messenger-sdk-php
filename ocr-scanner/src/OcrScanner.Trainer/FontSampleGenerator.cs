using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Linq;
using OcrScanner.Imaging;
using OcrScanner.Recognition;

namespace OcrScanner.Trainer
{
    /// <summary>
    /// Makes printed-text training samples by drawing every character with the fonts installed
    /// on this machine, then thickening, shrinking and re-thresholding them to look like scans.
    /// </summary>
    internal static class FontSampleGenerator
    {
        private static readonly string[] SkipFontWords =
        {
            "symbol", "dings", "emoji", "math", "icon", "awesome", "webdings", "marlett", "holomdl", "mt extra",
            "barcode", "music", "braille", "ornament"
        };

        /// <summary>Every character drawn: all labels plus the lower-case forms of merged letters.</summary>
        public static readonly string TrainingChars = CharacterSet.Labels + CharacterSet.CaseMerged.ToLowerInvariant();

        public static List<string> UsableFontFamilies()
        {
            var names = new List<string>();
            using (var fonts = new InstalledFontCollection())
            {
                foreach (var family in fonts.Families)
                {
                    string lower = family.Name.ToLowerInvariant();
                    if (SkipFontWords.Any(lower.Contains)) continue;
                    if (!family.IsStyleAvailable(FontStyle.Regular)) continue;
                    if (!RendersLatin(family)) continue;
                    names.Add(family.Name);
                }
            }
            names.Sort(StringComparer.OrdinalIgnoreCase);
            return names;
        }

        private static bool RendersLatin(FontFamily family)
        {
            try
            {
                var a = Render(family, FontStyle.Regular, 'A', 48);
                var g = Render(family, FontStyle.Regular, 'g', 48);
                var b = Render(family, FontStyle.Regular, 'B', 48);
                if (a == null || g == null || b == null) return false;
                // Fonts without Latin glyphs often draw the same "missing" box for everything.
                return !(a.Width == b.Width && a.Height == b.Height && a.Width == g.Width && a.Height == g.Height);
            }
            catch (Exception)
            {
                return false;
            }
        }

        public static List<Sample> Generate(IEnumerable<string> familyNames, int variantsPerGlyph, int seed, Action<string> log)
        {
            var rng = new Random(seed);
            var samples = new List<Sample>();
            var styles = new[] { FontStyle.Regular, FontStyle.Bold, FontStyle.Italic };
            foreach (string name in familyNames)
            {
                using (var family = new FontFamily(name))
                {
                    foreach (var style in styles)
                    {
                        if (!family.IsStyleAvailable(style)) continue;
                        foreach (char c in TrainingChars)
                        {
                            int cls = CharacterSet.Labels.IndexOf(CharacterSet.ToLabel(c));
                            Glyph glyph = Render(family, style, c, 64);
                            if (glyph == null) continue;
                            for (int v = 0; v < variantsPerGlyph; v++)
                            {
                                samples.Add(new Sample(Degrade(glyph, rng), cls));
                            }
                        }
                    }
                }
                if (log != null) log("  font: " + name);
            }
            return samples;
        }

        internal sealed class Glyph
        {
            public float[] Ink;
            public int Width;
            public int Height;
        }

        /// <summary>Draws one character large and returns its tightly cropped ink.</summary>
        internal static Glyph Render(FontFamily family, FontStyle style, char c, float emPixels)
        {
            int size = (int)(emPixels * 2.5f);
            using (var bmp = new Bitmap(size, size))
            {
                using (var g = Graphics.FromImage(bmp))
                using (var font = new Font(family, emPixels, style, GraphicsUnit.Pixel))
                using (var format = new StringFormat(StringFormat.GenericTypographic))
                {
                    g.Clear(Color.White);
                    g.TextRenderingHint = TextRenderingHint.AntiAlias;
                    g.SmoothingMode = SmoothingMode.AntiAlias;
                    format.Alignment = StringAlignment.Center;
                    format.LineAlignment = StringAlignment.Center;
                    g.DrawString(c.ToString(), font, Brushes.Black, new RectangleF(0, 0, size, size), format);
                }
                var gray = GrayImage.FromBitmap(bmp);
                int x0 = size, y0 = size, x1 = -1, y1 = -1;
                for (int y = 0; y < size; y++)
                {
                    for (int x = 0; x < size; x++)
                    {
                        if (gray.Data[y * size + x] < 128)
                        {
                            if (x < x0) x0 = x;
                            if (x > x1) x1 = x;
                            if (y < y0) y0 = y;
                            if (y > y1) y1 = y;
                        }
                    }
                }
                if (x1 < 0) return null;
                int w = x1 - x0 + 1, h = y1 - y0 + 1;
                var ink = new float[w * h];
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                        ink[y * w + x] = (255 - gray.Data[(y + y0) * size + x + x0]) / 255f;
                return new Glyph { Ink = ink, Width = w, Height = h };
            }
        }

        /// <summary>Random thickness, scan resolution and threshold, then normalise to 28x28.</summary>
        private static float[] Degrade(Glyph glyph, Random rng)
        {
            float[] ink = glyph.Ink;
            int w = glyph.Width, h = glyph.Height;

            // Thicken by 0-2 px at the 64 px drawing size (pens and bold scans are thicker).
            int dilate = rng.Next(3);
            for (int i = 0; i < dilate; i++)
            {
                ink = Dilate(ink, ref w, ref h);
            }

            // Shrink to a random "scanned" glyph height, 9-40 px, then re-threshold.
            int targetH = 9 + rng.Next(32);
            double scale = Math.Min(1.0, (double)targetH / Math.Max(w, h));
            int sw = Math.Max(1, (int)Math.Round(w * scale)), sh = Math.Max(1, (int)Math.Round(h * scale));
            float[] small = Resampler.AreaResize(ink, w, h, sw, sh);
            float threshold = 0.35f + (float)rng.NextDouble() * 0.25f;
            for (int i = 0; i < small.Length; i++) small[i] = small[i] >= threshold ? 1f : 0f;

            // Re-crop (thresholding can empty edge rows), then normalise.
            int x0 = sw, y0 = sh, x1 = -1, y1 = -1;
            for (int y = 0; y < sh; y++)
                for (int x = 0; x < sw; x++)
                    if (small[y * sw + x] > 0)
                    {
                        if (x < x0) x0 = x;
                        if (x > x1) x1 = x;
                        if (y < y0) y0 = y;
                        if (y > y1) y1 = y;
                    }
            if (x1 < 0) return GlyphNormalizer.Normalize(ink, w, h);
            int cw = x1 - x0 + 1, ch = y1 - y0 + 1;
            var crop = new float[cw * ch];
            for (int y = 0; y < ch; y++) Array.Copy(small, (y + y0) * sw + x0, crop, y * cw, cw);
            return GlyphNormalizer.Normalize(crop, cw, ch);
        }

        private static float[] Dilate(float[] src, ref int w, ref int h)
        {
            int nw = w + 2, nh = h + 2;
            var dst = new float[nw * nh];
            for (int y = 0; y < nh; y++)
            {
                for (int x = 0; x < nw; x++)
                {
                    float m = 0;
                    for (int dy = -1; dy <= 1; dy++)
                    {
                        int sy = y - 1 + dy;
                        if (sy < 0 || sy >= h) continue;
                        for (int dx = -1; dx <= 1; dx++)
                        {
                            int sx = x - 1 + dx;
                            if (sx < 0 || sx >= w) continue;
                            float v = src[sy * w + sx];
                            if (v > m) m = v;
                        }
                    }
                    dst[y * nw + x] = m;
                }
            }
            w = nw;
            h = nh;
            return dst;
        }
    }
}
