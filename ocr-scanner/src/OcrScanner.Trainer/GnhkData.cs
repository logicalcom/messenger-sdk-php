using System;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using OcrScanner.Imaging;
using OcrScanner.NeuralNet;
using OcrScanner.Recognition;

namespace OcrScanner.Trainer
{
    /// <summary>
    /// Real handwriting photographed with phones: the GNHK dataset (GoodNotes, CC BY 4.0), or any
    /// folder in the same layout: page.jpg + page.json, where the JSON is a list of words
    /// {"text": "...", "polygon": {"x0":..,"y0":..,..,"x3":..,"y3":..}, "line_idx": n}.
    /// Words whose text is like "%math%" (not transcribed) are never used as targets.
    ///
    /// Pages are read once; each text line is kept as a small grey crop (about 48 pixels per word
    /// height) with the word outlines, so training can cut out any run of 1-4 words from it.
    /// </summary>
    internal sealed class GnhkData
    {
        private sealed class Word
        {
            public string Text;
            public int Left, Right;   // in the line crop
            public bool Usable;
            public PointF[] Polygon;  // in the line crop
        }

        private sealed class Line
        {
            public GrayImage Crop;
            public List<Word> Words = new List<Word>();
        }

        private readonly List<Line> _lines = new List<Line>();
        private readonly int _downsample;

        public int LineCount { get { return _lines.Count; } }
        public int WordCount { get { return _lines.Sum(l => l.Words.Count(w => w.Usable)); } }

        public GnhkData(string folder, int downsample, Action<string> log)
        {
            _downsample = downsample;
            var files = Directory.GetFiles(folder, "*.json", SearchOption.AllDirectories).OrderBy(f => f, StringComparer.Ordinal).ToList();
            int done = 0;
            foreach (string json in files)
            {
                string jpg = Path.ChangeExtension(json, ".jpg");
                if (!File.Exists(jpg)) continue;
                try { LoadPage(jpg, json); }
                catch (Exception ex) { if (log != null) log("  skipped " + jpg + ": " + ex.Message); }
                if (++done % 100 == 0 && log != null) log("  " + done + "/" + files.Count + " pages");
            }
        }

        private void LoadPage(string jpg, string json)
        {
            var items = MiniJson.Parse(File.ReadAllText(json)) as List<object>;
            if (items == null) return;
            GrayImage page;
            using (var img = Image.FromFile(jpg)) page = GrayImage.FromBitmap(img);

            var byLine = new Dictionary<int, List<KeyValuePair<string, PointF[]>>>();
            foreach (var o in items)
            {
                var d = o as Dictionary<string, object>;
                if (d == null || !d.ContainsKey("polygon") || !d.ContainsKey("text")) continue;
                var poly = d["polygon"] as Dictionary<string, object>;
                if (poly == null) continue;
                var pts = new PointF[4];
                for (int k = 0; k < 4; k++)
                {
                    pts[k] = new PointF(Convert.ToSingle(poly["x" + k], CultureInfo.InvariantCulture),
                                        Convert.ToSingle(poly["y" + k], CultureInfo.InvariantCulture));
                }
                int line = d.ContainsKey("line_idx") ? Convert.ToInt32(d["line_idx"], CultureInfo.InvariantCulture) : byLine.Count;
                List<KeyValuePair<string, PointF[]>> list;
                if (!byLine.TryGetValue(line, out list)) byLine[line] = list = new List<KeyValuePair<string, PointF[]>>();
                list.Add(new KeyValuePair<string, PointF[]>((string)d["text"], pts));
            }

            foreach (var kv in byLine)
            {
                var words = kv.Value.OrderBy(w => w.Value.Min(p => p.X)).ToList();
                float minX = words.Min(w => w.Value.Min(p => p.X)), maxX = words.Max(w => w.Value.Max(p => p.X));
                float minY = words.Min(w => w.Value.Min(p => p.Y)), maxY = words.Max(w => w.Value.Max(p => p.Y));
                var heights = words.Select(w => (double)(w.Value.Max(p => p.Y) - w.Value.Min(p => p.Y))).OrderBy(h => h).ToList();
                double wordH = Math.Max(4, heights[heights.Count / 2]);
                float margin = (float)(wordH * 0.15);
                int x0 = Math.Max(0, (int)(minX - margin)), y0 = Math.Max(0, (int)(minY - margin));
                int x1 = Math.Min(page.Width - 1, (int)(maxX + margin)), y1 = Math.Min(page.Height - 1, (int)(maxY + margin));
                if (x1 <= x0 || y1 <= y0) continue;

                double scale = Math.Min(1.0, 48.0 / wordH);
                int cw = x1 - x0 + 1, ch = y1 - y0 + 1;
                int sw = Math.Max(1, (int)(cw * scale)), sh = Math.Max(1, (int)(ch * scale));
                var src = new float[cw * ch];
                for (int y = 0; y < ch; y++)
                    for (int x = 0; x < cw; x++)
                        src[y * cw + x] = page.Data[(y0 + y) * page.Width + x0 + x];
                float[] dst = scale < 1 ? Resampler.AreaResize(src, cw, ch, sw, sh) : src;
                var crop = new GrayImage(sw, sh);
                for (int i = 0; i < dst.Length; i++) crop.Data[i] = (byte)Math.Max(0, Math.Min(255, dst[i] + 0.5f));

                var line = new Line { Crop = crop };
                foreach (var w in words)
                {
                    var pts = w.Value.Select(p => new PointF((float)((p.X - x0) * scale), (float)((p.Y - y0) * scale))).ToArray();
                    string text = LineCharacters.Normalize(w.Key);
                    bool usable = !(text.StartsWith("%", StringComparison.Ordinal) && text.EndsWith("%", StringComparison.Ordinal))
                                  && text.Length > 0 && LineCharacters.ToTarget(text) != null;
                    line.Words.Add(new Word
                    {
                        Text = text,
                        Usable = usable,
                        Polygon = pts,
                        Left = (int)Math.Floor(pts.Min(p => p.X)),
                        Right = (int)Math.Ceiling(pts.Max(p => p.X))
                    });
                }
                _lines.Add(line);
            }
        }

        /// <summary>A random run of 1-4 usable words from a random line.</summary>
        public LineSample Sample(Random r)
        {
            for (int attempt = 0; attempt < 20; attempt++)
            {
                var line = _lines[r.Next(_lines.Count)];
                int start = r.Next(line.Words.Count);
                if (!line.Words[start].Usable) continue;
                int maxLen = 1;
                while (start + maxLen < line.Words.Count && maxLen < 4 && line.Words[start + maxLen].Usable) maxLen++;
                int len = 1 + r.Next(maxLen);
                var s = Cut(line, start, len, r, true);
                if (s != null) return s;
            }
            return null;
        }

        /// <summary>Fixed test lines: every usable word, and every whole line whose words are all usable.</summary>
        public List<LineSample> TestSet(int max, int seed)
        {
            var r = new Random(seed);
            var result = new List<LineSample>();
            foreach (var line in _lines)
            {
                bool all = line.Words.All(w => w.Usable);
                if (all && line.Words.Count > 1)
                {
                    var s = Cut(line, 0, line.Words.Count, r, false);
                    if (s != null) result.Add(s);
                }
                for (int i = 0; i < line.Words.Count; i++)
                {
                    if (!line.Words[i].Usable) continue;
                    var s = Cut(line, i, 1, r, false);
                    if (s != null) result.Add(s);
                }
            }
            // Shuffle with a fixed seed and cap the size.
            for (int i = result.Count - 1; i > 0; i--)
            {
                int j = r.Next(i + 1);
                var t = result[i]; result[i] = result[j]; result[j] = t;
            }
            return result.Count > max ? result.GetRange(0, max) : result;
        }

        private LineSample Cut(Line line, int start, int len, Random r, bool augment)
        {
            var words = line.Words.GetRange(start, len);
            var crop = line.Crop;
            float m = crop.Height * 0.1f;
            int x0 = Math.Max(0, (int)(words.Min(w => w.Left) - m)), x1 = Math.Min(crop.Width - 1, (int)(words.Max(w => w.Right) + m));
            int w0 = x1 - x0 + 1, h = crop.Height;
            if (w0 < 4) return null;

            var img = new GrayImage(w0, h);
            for (int y = 0; y < h; y++) Array.Copy(crop.Data, y * crop.Width + x0, img.Data, y * w0, w0);

            // Keep only pixels inside (or very near) the chosen words' outlines.
            var keep = new byte[w0 * h];
            using (var bmp = new Bitmap(w0, h, System.Drawing.Imaging.PixelFormat.Format24bppRgb))
            using (var g = Graphics.FromImage(bmp))
            using (var pen = new Pen(Color.White, Math.Max(2f, h * 0.06f)))
            {
                g.Clear(Color.Black);
                foreach (var w in words)
                {
                    var pts = w.Polygon.Select(p => new PointF(p.X - x0, p.Y)).ToArray();
                    g.FillPolygon(Brushes.White, pts);
                    g.DrawPolygon(pen, pts);
                }
                var data = bmp.LockBits(new Rectangle(0, 0, w0, h), System.Drawing.Imaging.ImageLockMode.ReadOnly, System.Drawing.Imaging.PixelFormat.Format24bppRgb);
                var row = new byte[data.Stride];
                for (int y = 0; y < h; y++)
                {
                    System.Runtime.InteropServices.Marshal.Copy(data.Scan0 + y * data.Stride, row, 0, data.Stride);
                    for (int x = 0; x < w0; x++) keep[y * w0 + x] = row[x * 3] > 127 ? (byte)1 : (byte)0;
                }
                bmp.UnlockBits(data);
            }

            if (augment)
            {
                double s = 0.35 + r.NextDouble() * 0.65;
                if (s < 0.95 && h * s >= 10)
                {
                    int nw = Math.Max(4, (int)(w0 * s)), nh = Math.Max(4, (int)(h * s));
                    img = img.Resize(nw, nh);
                    var km = new float[keep.Length];
                    for (int i = 0; i < keep.Length; i++) km[i] = keep[i];
                    float[] ks = Resampler.AreaResize(km, w0, h, nw, nh);
                    keep = new byte[nw * nh];
                    for (int i = 0; i < keep.Length; i++) keep[i] = ks[i] > 0.3f ? (byte)1 : (byte)0;
                }
            }
            string text = string.Join(" ", words.Select(w => w.Text));
            return LineSynth.Finish(img, text, r, _downsample, keep);
        }
    }
}
