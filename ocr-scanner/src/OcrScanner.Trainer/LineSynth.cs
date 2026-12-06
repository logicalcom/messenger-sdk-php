using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Drawing.Text;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using OcrScanner.Imaging;
using OcrScanner.NeuralNet;
using OcrScanner.Recognition;

namespace OcrScanner.Trainer
{
    /// <summary>
    /// Draws text lines for training the line model:
    ///  * with handwriting fonts (joined-up script and print-style) from a folder of .ttf files,
    ///  * with printed fonts installed on the machine (typed and printed labels),
    ///  * from real handwritten characters (EMNIST) placed side by side like hand printing,
    /// then distorts them like real writing and real photos (slant, wavy baseline, pen width,
    /// blur, uneven light, noise, JPEG artefacts, low resolution), and prepares them exactly as
    /// the scanner prepares the lines it finds.
    /// </summary>
    internal sealed class LineSynth
    {
        private readonly List<FontFamily> _handFonts = new List<FontFamily>();
        private readonly List<string> _printFonts;
        // One collection for the whole process: on some GDI+ implementations a second
        // PrivateFontCollection makes the fonts of the first unusable.
        private static PrivateFontCollection _collection;
        private static readonly Dictionary<string, FontFamily> FamilyByFile = new Dictionary<string, FontFamily>(StringComparer.OrdinalIgnoreCase);
        private static readonly object FontLock = new object();
        private readonly Dictionary<int, List<Sample>> _emnistByClass = new Dictionary<int, List<Sample>>();
        private readonly int _downsample;

        public int HandFontCount { get { return _handFonts.Count; } }

        /// <summary>Family names of the handwriting fonts in a folder (to keep them out of the printed list).</summary>
        public static HashSet<string> HandFamilyNames(string handFontFolder)
        {
            var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var fam in LoadFolder(handFontFolder).Values) if (fam != null) names.Add(fam.Name);
            return names;
        }

        /// <summary>Loads every .ttf in the folder into the shared collection; file path -> family.</summary>
        private static Dictionary<string, FontFamily> LoadFolder(string folder)
        {
            var result = new Dictionary<string, FontFamily>(StringComparer.OrdinalIgnoreCase);
            if (folder == null || !Directory.Exists(folder)) return result;
            lock (FontLock)
            {
                if (_collection == null) _collection = new PrivateFontCollection();
                foreach (string f in Directory.GetFiles(folder, "*.ttf").OrderBy(x => x, StringComparer.OrdinalIgnoreCase))
                {
                    string key = Path.GetFullPath(f);
                    if (!FamilyByFile.ContainsKey(key))
                    {
                        var before = new HashSet<string>(_collection.Families.Select(x => x.Name));
                        try { _collection.AddFontFile(f); }
                        catch (Exception) { continue; }
                        var added = _collection.Families.FirstOrDefault(x => !before.Contains(x.Name));
                        // Mono draws text through fontconfig and can't see private fonts; if the
                        // same font is installed, use the installed one.
                        if (added != null)
                        {
                            try
                            {
                                var installed = new FontFamily(added.Name);
                                if (installed.Name == added.Name) added = installed;
                            }
                            catch (ArgumentException) { }
                        }
                        FamilyByFile[key] = added;
                    }
                    result[key] = FamilyByFile[key];
                }
            }
            return result;
        }

        public int PrintFontCount { get { return _printFonts.Count; } }
        public bool HasEmnist { get { return _emnistByClass.Count > 0; } }

        public LineSynth(string handFontFolder, List<string> printFonts, List<Sample> emnist, int downsample, Func<string, bool> excludeFont = null)
        {
            _downsample = downsample;
            _printFonts = printFonts ?? new List<string>();
            if (handFontFolder != null && Directory.Exists(handFontFolder))
            {
                foreach (var kv in LoadFolder(handFontFolder))
                {
                    var fam = kv.Value;
                    if (fam == null || !fam.IsStyleAvailable(FontStyle.Regular)) continue;
                    if (excludeFont != null && excludeFont(Path.GetFileNameWithoutExtension(kv.Key))) continue;
                    if (!_handFonts.Contains(fam)) _handFonts.Add(fam);
                }
            }
            if (emnist != null)
            {
                foreach (var s in emnist)
                {
                    List<Sample> list;
                    if (!_emnistByClass.TryGetValue(s.Label, out list)) _emnistByClass[s.Label] = list = new List<Sample>();
                    list.Add(s);
                }
            }
        }

        public enum Kind { HandFont, PrintFont, Emnist }

        /// <summary>Set OCR_TRAINER_DEBUG=1 to see why lines fail to render.</summary>
        private static readonly bool Debug = Environment.GetEnvironmentVariable("OCR_TRAINER_DEBUG") == "1";

        /// <summary>A finished training line, or null if this attempt didn't work out.</summary>
        public LineSample Make(Kind kind, string text, Random r)
        {
            try { return MakeUnsafe(kind, text, r); }
            catch (Exception ex) when (ex is ArgumentException || ex is ExternalException)
            {
                if (Debug) Console.Error.WriteLine(kind + " \"" + text + "\": " + ex);
                return null;
            }
        }

        private LineSample MakeUnsafe(Kind kind, string text, Random r)
        {
            GrayImage img;
            switch (kind)
            {
                case Kind.HandFont:
                    if (_handFonts.Count == 0) return null;
                    img = RenderFont(_handFonts[r.Next(_handFonts.Count)], FontStyle.Regular, text, r, true);
                    break;
                case Kind.PrintFont:
                {
                    if (_printFonts.Count == 0) return null;
                    FontFamily family;
                    try { family = new FontFamily(_printFonts[r.Next(_printFonts.Count)]); }
                    catch (ArgumentException) { return null; }
                    using (var fam = family)
                    {
                        var style = r.NextDouble() < 0.25 && fam.IsStyleAvailable(FontStyle.Bold) ? FontStyle.Bold
                                  : r.NextDouble() < 0.15 && fam.IsStyleAvailable(FontStyle.Italic) ? FontStyle.Italic : FontStyle.Regular;
                        img = RenderFont(fam, style, text, r, false);
                    }
                    break;
                }
                default:
                    text = new string(text.Where(c => c == ' ' || CharacterSet.Labels.IndexOf(CharacterSet.ToLabel(c)) >= 0).ToArray()).Trim();
                    while (text.Contains("  ")) text = text.Replace("  ", " ");
                    if (text.Length == 0 || !HasEmnist) return null;
                    img = ComposeEmnist(text, r);
                    break;
            }
            if (img == null) return null;
            img = Degrade(img, r, kind != Kind.PrintFont);
            return Finish(img, text, r, _downsample);
        }

        // ------------------------------------------------------------------ font rendering

        // libgdiplus (Mono) crashes when several threads draw text at once.
        private static readonly bool IsMono = Type.GetType("Mono.Runtime") != null;
        private static readonly object DrawLock = new object();

        private GrayImage RenderFont(FontFamily family, FontStyle style, string text, Random r, bool handwriting)
        {
            if (!IsMono) return RenderFontUnlocked(family, style, text, r, handwriting);
            lock (DrawLock) return RenderFontUnlocked(family, style, text, r, handwriting);
        }

        private GrayImage RenderFontUnlocked(FontFamily family, FontStyle style, string text, Random r, bool handwriting)
        {
            float em = 56f;
            string[] words = text.Split(' ');
            using (var font = new Font(family, em, style, GraphicsUnit.Pixel))
            using (var probe = new Bitmap(8, 8))
            using (var pg = Graphics.FromImage(probe))
            {
                var fmt = StringFormat.GenericTypographic;
                var sizes = words.Select(w => w.Length == 0 ? new SizeF(0, em) : pg.MeasureString(w, font, PointF.Empty, fmt)).ToArray();
                float space = pg.MeasureString("n", font, PointF.Empty, fmt).Width * (float)(0.6 + r.NextDouble() * (handwriting ? 1.2 : 0.5));
                float lineH = LineHeight(family, style, em);
                float total = sizes.Sum(s => s.Width) + space * (words.Length - 1);
                if (total <= 0) return null;

                double slant = handwriting ? (r.NextDouble() - 0.5) * 0.7 : (r.NextDouble() < 0.85 ? 0 : (r.NextDouble() - 0.5) * 0.3);
                double angle = (r.NextDouble() - 0.5) * (handwriting ? 5 : 2);
                float pad = em * 0.8f + (float)Math.Abs(slant) * lineH;
                int bw = (int)(total + 2 * pad + em), bh = (int)(lineH * 1.9 + 2 * em * 0.3);
                if (bw > 6000) return null;

                using (var bmp = new Bitmap(bw, bh, PixelFormat.Format24bppRgb))
                using (var g = Graphics.FromImage(bmp))
                {
                    g.Clear(Color.White);
                    g.SmoothingMode = SmoothingMode.AntiAlias;
                    g.TextRenderingHint = TextRenderingHint.AntiAlias;
                    g.TranslateTransform(bw / 2f, bh / 2f);
                    g.RotateTransform((float)angle);
                    g.MultiplyTransform(new Matrix(1, 0, (float)-slant, 1, 0, 0));
                    g.TranslateTransform(-bw / 2f, -bh / 2f);

                    float x = pad;
                    float baseY = (bh - lineH) / 2f;
                    double wave = r.NextDouble() * (handwriting ? 0.12 : 0.02), phase = r.NextDouble() * 6.28, freq = 0.5 + r.NextDouble() * 2;
                    using (var brush = new SolidBrush(Color.Black))
                    {
                        for (int i = 0; i < words.Length; i++)
                        {
                            float y = baseY + (float)(Math.Sin(phase + freq * x / total * 6.28) * wave * em);
                            if (handwriting) y += (float)((r.NextDouble() - 0.5) * 0.08 * em);
                            if (handwriting && r.NextDouble() < 0.3)
                            {
                                // Slightly different size per word, as people write.
                                var state = g.Save();
                                float s = (float)(0.9 + r.NextDouble() * 0.2);
                                g.TranslateTransform(x, y + lineH);
                                g.ScaleTransform(s, s);
                                g.DrawString(words[i], font, brush, 0, -lineH, fmt);
                                g.Restore(state);
                                x += sizes[i].Width * s;
                            }
                            else
                            {
                                g.DrawString(words[i], font, brush, x, y, fmt);
                                x += sizes[i].Width;
                            }
                            x += space * (float)(handwriting ? 0.7 + r.NextDouble() * 0.6 : 0.9 + r.NextDouble() * 0.2);
                        }
                    }
                    var img = GrayImage.FromBitmap(bmp);
                    return TrimWhite(img, 6);
                }
            }
        }

        private static float LineHeight(FontFamily family, FontStyle style, float em)
        {
            // Font.GetHeight() fails for fonts loaded from files on Mono, so use the family metrics.
            try
            {
                float h = em * family.GetLineSpacing(style) / family.GetEmHeight(style);
                if (h > em * 0.8f && h < em * 3f) return h;
            }
            catch (ArgumentException) { }
            return em * 1.3f;
        }

        // ------------------------------------------------------------------ EMNIST hand printing

        private static readonly string Ascenders = "bdfhklt";
        private static readonly string Descenders = "gjpqy";

        private GrayImage ComposeEmnist(string text, Random r)
        {
            const int capH = 48;
            double xRatio = 0.55 + r.NextDouble() * 0.15;
            double slant = (r.NextDouble() - 0.5) * 0.5;
            double gapMean = (r.NextDouble() * 0.25 - 0.02) * capH;
            var placed = new List<KeyValuePair<float[], Rectangle>>();
            int x = 10;
            foreach (char c in text)
            {
                if (c == ' ')
                {
                    x += (int)(capH * (0.35 + r.NextDouble() * 0.5));
                    continue;
                }
                List<Sample> pool;
                int cls = CharacterSet.Labels.IndexOf(CharacterSet.ToLabel(c));
                if (cls < 0 || !_emnistByClass.TryGetValue(cls, out pool)) return null;
                var sample = pool[r.Next(pool.Count)];

                // Crop the glyph to its ink.
                float[] px = sample.Pixels;
                int gx0 = 28, gx1 = -1, gy0 = 28, gy1 = -1;
                for (int yy = 0; yy < 28; yy++)
                    for (int xx = 0; xx < 28; xx++)
                        if (px[yy * 28 + xx] > 0.2f)
                        {
                            if (xx < gx0) gx0 = xx; if (xx > gx1) gx1 = xx;
                            if (yy < gy0) gy0 = yy; if (yy > gy1) gy1 = yy;
                        }
                if (gx1 < 0) continue;
                int gw = gx1 - gx0 + 1, gh = gy1 - gy0 + 1;

                bool lower = char.IsLower(c);
                double h;
                int top;
                int baseline = capH + 4;
                if (!lower || Ascenders.IndexOf(c) >= 0) { h = capH; top = baseline - capH; }
                else if (Descenders.IndexOf(c) >= 0) { h = capH * xRatio * 1.45; top = baseline - (int)(capH * xRatio); }
                else if (c == 'i') { h = capH * 0.8; top = baseline - (int)h; }
                else { h = capH * xRatio; top = baseline - (int)h; }
                if (c == 'f' && r.NextDouble() < 0.5) h *= 1.2;
                h *= 0.92 + r.NextDouble() * 0.16;
                top += (int)((r.NextDouble() - 0.5) * 0.08 * capH);
                double sc = h / gh;
                int dw = Math.Max(1, (int)Math.Round(gw * sc)), dh = Math.Max(1, (int)Math.Round(gh * sc));
                if (gw < gh * 0.25 && dw > dh * 0.3) dw = Math.Max(1, (int)(dh * 0.2)); // keep 1, l, I thin

                var crop = new float[gw * gh];
                for (int yy = 0; yy < gh; yy++) Array.Copy(px, (gy0 + yy) * 28 + gx0, crop, yy * gw, gw);
                float[] scaled = Resampler.AreaResize(crop, gw, gh, dw, dh);
                placed.Add(new KeyValuePair<float[], Rectangle>(scaled, new Rectangle(x, top, dw, dh)));
                x += dw + (int)Math.Round(gapMean + (r.NextDouble() - 0.5) * 0.12 * capH);
                if (x > 5000) return null;
            }
            if (placed.Count == 0) return null;

            int width = x + 20 + (int)(Math.Abs(slant) * capH * 2), height = capH * 2 + 20;
            var ink = new float[width * height];
            int shift = slant > 0 ? (int)(slant * height) : 0;
            foreach (var p in placed)
            {
                var rect = p.Value;
                for (int yy = 0; yy < rect.Height; yy++)
                {
                    int ty = rect.Y + yy + 10;
                    if (ty < 0 || ty >= height) continue;
                    int sx = (int)Math.Round(-slant * ty) + shift;
                    for (int xx = 0; xx < rect.Width; xx++)
                    {
                        int tx = rect.X + xx + sx;
                        if (tx < 0 || tx >= width) continue;
                        float v = p.Key[yy * rect.Width + xx];
                        if (v > ink[ty * width + tx]) ink[ty * width + tx] = v;
                    }
                }
            }
            var img = new GrayImage(width, height);
            for (int i = 0; i < ink.Length; i++) img.Data[i] = (byte)(255 - Math.Min(1f, ink[i] * 1.2f) * 255);
            return TrimWhite(img, 6);
        }

        // ------------------------------------------------------------------ degradation

        /// <summary>Makes a clean black-on-white line look like a real scan or photo.</summary>
        internal static GrayImage Degrade(GrayImage img, Random r, bool pen)
        {
            int w = img.Width, h = img.Height;
            var v = new float[w * h];
            for (int i = 0; i < v.Length; i++) v[i] = (255 - img.Data[i]) / 255f; // ink 0..1

            // Shrink to the size text has on a real page (ink line height about 14..60 px).
            int inkH = InkRows(v, w, h);
            double target = 14 + Math.Pow(r.NextDouble(), 1.3) * 46;
            double s = Math.Min(1.0, target / Math.Max(1, inkH));

            // Pen width (thickening only where the text stays big enough not to clog).
            double pw = r.NextDouble();
            if (pw < (pen ? 0.15 : 0.12) && target > 26) v = MaxFilter(v, w, h);
            else if (pw < 0.25) v = MinFilter(v, w, h);

            int nw = Math.Max(4, (int)(w * s)), nh = Math.Max(4, (int)(h * s));
            if (s < 0.98) v = Resampler.AreaResize(v, w, h, nw, nh);
            else { nw = w; nh = h; }
            if (r.NextDouble() < 0.3) Resampler.Blur3(v, nw, nh);

            // Paper, ink colour, uneven light, noise.
            double paper = 150 + r.NextDouble() * 105;
            double inkLevel = r.NextDouble() * Math.Min(110, paper - 50);
            double gx = (r.NextDouble() - 0.5) * 60, gy = (r.NextDouble() - 0.5) * 40;
            double noise = r.NextDouble() < 0.5 ? r.NextDouble() * 18 : 0;
            var outImg = new GrayImage(nw, nh);
            for (int y = 0; y < nh; y++)
            {
                for (int x = 0; x < nw; x++)
                {
                    double bg = paper + gx * (x / (double)nw - 0.5) + gy * (y / (double)nh - 0.5);
                    double val = bg - v[y * nw + x] * (bg - inkLevel);
                    if (noise > 0) val += (r.NextDouble() + r.NextDouble() - 1) * noise;
                    outImg.Data[y * nw + x] = (byte)(val < 0 ? 0 : val > 255 ? 255 : val);
                }
            }

            // Envelope furniture: an underline or the edge of an address window now and then.
            if (r.NextDouble() < 0.08)
            {
                int ly = r.NextDouble() < 0.5 ? nh - 1 - r.Next(Math.Max(1, nh / 6)) : r.Next(Math.Max(1, nh / 8));
                byte lv = (byte)(inkLevel + r.NextDouble() * 40);
                for (int x = 0; x < nw; x++) outImg.Data[ly * nw + x] = lv;
            }

            if (r.NextDouble() < 0.5) outImg = JpegRoundTrip(outImg, 20 + r.Next(70));
            return outImg;
        }

        private static int InkRows(float[] v, int w, int h)
        {
            int y0 = -1, y1 = -1;
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    if (v[y * w + x] > 0.3f)
                    {
                        if (y0 < 0) y0 = y;
                        y1 = y;
                        break;
                    }
                }
            }
            return y0 < 0 ? h : y1 - y0 + 1;
        }

        private static float[] MaxFilter(float[] v, int w, int h)
        {
            var o = new float[v.Length];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    float m = 0;
                    for (int dy = -1; dy <= 1; dy++)
                    {
                        int yy = y + dy;
                        if (yy < 0 || yy >= h) continue;
                        for (int dx = -1; dx <= 1; dx++)
                        {
                            int xx = x + dx;
                            if (xx >= 0 && xx < w && v[yy * w + xx] > m) m = v[yy * w + xx];
                        }
                    }
                    o[y * w + x] = m;
                }
            return o;
        }

        private static float[] MinFilter(float[] v, int w, int h)
        {
            var o = new float[v.Length];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    float m = v[y * w + x];
                    if (x > 0 && v[y * w + x - 1] < m) m = v[y * w + x - 1];
                    if (x < w - 1 && v[y * w + x + 1] < m) m = v[y * w + x + 1];
                    if (y > 0 && v[(y - 1) * w + x] < m) m = v[(y - 1) * w + x];
                    if (y < h - 1 && v[(y + 1) * w + x] < m) m = v[(y + 1) * w + x];
                    o[y * w + x] = m;
                }
            return o;
        }

        private static GrayImage JpegRoundTrip(GrayImage img, int quality)
        {
            if (!IsMono) return JpegRoundTripUnlocked(img, quality);
            lock (DrawLock) return JpegRoundTripUnlocked(img, quality);
        }

        private static GrayImage JpegRoundTripUnlocked(GrayImage img, int quality)
        {
            var codec = ImageCodecInfo.GetImageEncoders().FirstOrDefault(c => c.FormatID == ImageFormat.Jpeg.Guid);
            if (codec == null) return img;
            using (var bmp = img.ToBitmap())
            using (var ms = new MemoryStream())
            using (var ps = new EncoderParameters(1))
            {
                ps.Param[0] = new EncoderParameter(System.Drawing.Imaging.Encoder.Quality, (long)quality);
                bmp.Save(ms, codec, ps);
                ms.Position = 0;
                using (var back = Image.FromStream(ms)) return GrayImage.FromBitmap(back);
            }
        }

        private static GrayImage TrimWhite(GrayImage img, int margin)
        {
            int w = img.Width, h = img.Height, x0 = w, x1 = -1, y0 = h, y1 = -1;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    if (img.Data[y * w + x] < 200)
                    {
                        if (x < x0) x0 = x; if (x > x1) x1 = x;
                        if (y < y0) y0 = y; if (y > y1) y1 = y;
                    }
            if (x1 < 0) return null;
            x0 = Math.Max(0, x0 - margin); y0 = Math.Max(0, y0 - margin);
            x1 = Math.Min(w - 1, x1 + margin); y1 = Math.Min(h - 1, y1 + margin);
            int nw = x1 - x0 + 1, nh = y1 - y0 + 1;
            var o = new GrayImage(nw, nh);
            for (int y = 0; y < nh; y++) Array.Copy(img.Data, (y0 + y) * w + x0, o.Data, y * nw, nw);
            return o;
        }

        // ------------------------------------------------------------------ to network input

        /// <summary>
        /// Black-and-white, find the ink, prepare as the scanner does. <paramref name="r"/> picks
        /// the thresholding method so the model sees the results of both.
        /// </summary>
        internal static LineSample Finish(GrayImage img, string text, Random r, int downsample, byte[] keepMask = null)
        {
            int[] target = LineCharacters.ToTarget(text);
            if (target == null || target.Length == 0) return null;
            byte[] mask = r.NextDouble() < 0.6 ? Binarizer.Otsu(img) : Binarizer.Sauvola(img, Math.Max(15, (img.Height / 2) | 1));
            if (keepMask != null)
                for (int i = 0; i < mask.Length; i++) if (keepMask[i] == 0) mask[i] = 0;
            var map = ComponentMap.Build(mask, img.Width, img.Height);
            var ids = new HashSet<int>();
            foreach (var c in map.Components) if (c.Area >= 3) ids.Add(c.Id);
            if (ids.Count == 0) return null;
            float[] ink = LineImage.InkFromPage(img, map, ids, 0, 0, img.Width, img.Height);
            var prepared = LineImage.Prepare(ink, img.Width, img.Height, downsample);
            if (prepared == null) return null;
            // The model needs at least one column per character (two for doubled letters).
            if (prepared.Width / downsample < target.Length * 1.3 + 2) return null;
            if (prepared.Width > 3000) return null;
            return new LineSample { Image = prepared.Pixels, Width = prepared.Width, Target = target, Text = LineCharacters.Normalize(text) };
        }
    }
}
