using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Linq;
using System.Text;
using OcrScanner.Imaging;

namespace OcrScanner.Pdf
{
    /// <summary>What was found on one PDF page.</summary>
    public sealed class PdfPageContent
    {
        public int PageNumber;
        /// <summary>Text from the PDF's own text layer, line by line.</summary>
        public List<string> TextLines = new List<string>();
        public int MappedGlyphs;
        public int UnmappedGlyphs;
        public int ImageCount;
        public List<string> Warnings = new List<string>();

        /// <summary>True when the text layer is good enough to use instead of OCR.</summary>
        public bool HasUsableText
        {
            get
            {
                if (MappedGlyphs < 15) return false;
                if (UnmappedGlyphs > MappedGlyphs * 0.3) return false;
                string all = string.Join("", TextLines);
                int nonSpace = all.Count(c => !char.IsWhiteSpace(c));
                int alnum = all.Count(char.IsLetterOrDigit);
                return nonSpace > 0 && alnum >= nonSpace * 0.5;
            }
        }
    }

    /// <summary>Extracts the text layer and renders the images of a PDF page.</summary>
    public sealed class PdfPageReader : IContentListener
    {
        private readonly PdfPage _page;
        private readonly List<Glyph> _glyphs = new List<Glyph>();
        private readonly List<ImageItem> _images = new List<ImageItem>();

        private struct Glyph
        {
            public string Text;
            public double X, Y, EndX, EndY, Size;
        }

        private sealed class ImageItem
        {
            public PdfDictionary Dict;
            public byte[] Raw;
            public PdfDictionary Resources;
            public Matrix Ctm;
        }

        private int _mapped, _unmapped;

        private PdfPageReader(PdfPage page)
        {
            _page = page;
        }

        /// <summary>Reads a page. Call <see cref="RenderImages"/> afterwards if OCR is needed.</summary>
        public static PdfPageReader Read(PdfPage page, PdfPageContent content)
        {
            var reader = new PdfPageReader(page);
            try
            {
                new PdfContentProcessor(page.Document, reader).ProcessPage(page);
            }
            catch (Exception ex)
            {
                content.Warnings.Add("Content stream could not be fully read: " + ex.Message);
            }
            content.PageNumber = page.Number;
            content.MappedGlyphs = reader._mapped;
            content.UnmappedGlyphs = reader._unmapped;
            content.ImageCount = reader._images.Count;
            content.TextLines = reader.BuildLines();
            return reader;
        }

        public void OnGlyph(string text, double x, double y, double endX, double endY, double fontSize, bool mapped)
        {
            if (!mapped)
            {
                _unmapped++;
                return;
            }
            if (string.IsNullOrEmpty(text)) return;
            if (!string.IsNullOrWhiteSpace(text)) _mapped++;
            double dx, dy, ex, ey;
            ToDisplay(x, y, out dx, out dy);
            ToDisplay(endX, endY, out ex, out ey);
            _glyphs.Add(new Glyph { Text = text, X = dx, Y = dy, EndX = ex, EndY = ey, Size = Math.Max(1, fontSize) });
        }

        public void OnImage(PdfDictionary imageDict, byte[] rawData, PdfDictionary resources, Matrix ctm)
        {
            if (_images.Count < 500) _images.Add(new ImageItem { Dict = imageDict, Raw = rawData, Resources = resources, Ctm = ctm });
        }

        // ---------------------------------------------------------------- coordinates

        /// <summary>Displayed page size in points (after /Rotate).</summary>
        private double DisplayWidth { get { return _page.Rotate % 180 == 0 ? _page.WidthPoints : _page.HeightPoints; } }
        private double DisplayHeight { get { return _page.Rotate % 180 == 0 ? _page.HeightPoints : _page.WidthPoints; } }

        /// <summary>User space (y up) to displayed page coordinates (origin top-left, y down, rotation applied).</summary>
        private void ToDisplay(double x, double y, out double dx, out double dy)
        {
            double u = x - _page.Box[0];
            double v = _page.Box[3] - y;
            double w = _page.WidthPoints, h = _page.HeightPoints;
            switch (_page.Rotate)
            {
                case 90: dx = h - v; dy = u; break;
                case 180: dx = w - u; dy = h - v; break;
                case 270: dx = v; dy = w - u; break;
                default: dx = u; dy = v; break;
            }
        }

        // ---------------------------------------------------------------- text layer

        private List<string> BuildLines()
        {
            var result = new List<string>();
            if (_glyphs.Count == 0) return result;

            // Group by writing direction (0, 90, 180, 270 degrees) and rotate each group to horizontal.
            var groups = new Dictionary<int, List<Glyph>>();
            foreach (var g in _glyphs)
            {
                double ang = Math.Atan2(g.EndY - g.Y, g.EndX - g.X) * 180 / Math.PI;
                int dir = (((int)Math.Round(ang / 90.0) * 90) % 360 + 360) % 360;
                if (Math.Abs(g.EndX - g.X) < 1e-6 && Math.Abs(g.EndY - g.Y) < 1e-6) dir = 0;
                List<Glyph> list;
                if (!groups.TryGetValue(dir, out list)) groups[dir] = list = new List<Glyph>();
                list.Add(Rotate(g, dir));
            }

            foreach (int dir in groups.Keys.OrderBy(d => d))
            {
                var glyphs = groups[dir].OrderBy(g => g.Y).ToList();
                var lines = new List<List<Glyph>>();
                foreach (var g in glyphs)
                {
                    List<Glyph> best = null;
                    double bestDist = double.MaxValue;
                    // Compare with the last few lines only (glyphs are sorted by y).
                    for (int i = Math.Max(0, lines.Count - 3); i < lines.Count; i++)
                    {
                        var line = lines[i];
                        double ly = line.Average(q => q.Y);
                        double size = Math.Max(line.Max(q => q.Size), g.Size);
                        double dist = Math.Abs(ly - g.Y);
                        if (dist < size * 0.5 && dist < bestDist)
                        {
                            best = line;
                            bestDist = dist;
                        }
                    }
                    if (best == null) lines.Add(best = new List<Glyph>());
                    best.Add(g);
                }

                double prevY = double.NaN, prevSize = 0;
                foreach (var line in lines.OrderBy(l => l.Average(q => q.Y)))
                {
                    var sorted = line.OrderBy(q => q.X).ToList();
                    var sb = new StringBuilder();
                    double lastEnd = double.NaN;
                    string lastText = null;
                    double lastX = double.NaN;
                    foreach (var g in sorted)
                    {
                        // Skip "fake bold" duplicates drawn on top of each other.
                        if (g.Text == lastText && Math.Abs(g.X - lastX) < g.Size * 0.1) continue;
                        if (!double.IsNaN(lastEnd))
                        {
                            double gap = g.X - lastEnd;
                            bool hasSpace = sb.Length > 0 && sb[sb.Length - 1] == ' ';
                            if (gap > g.Size * 0.2 && !hasSpace && g.Text != " ") sb.Append(' ');
                        }
                        if (!(g.Text == " " && sb.Length > 0 && sb[sb.Length - 1] == ' ')) sb.Append(g.Text);
                        lastEnd = Math.Max(g.EndX, g.X);
                        lastText = g.Text;
                        lastX = g.X;
                    }
                    string text = sb.ToString().Trim();
                    if (text.Length == 0) continue;

                    double y = line.Average(q => q.Y);
                    double size = line.Max(q => q.Size);
                    if (!double.IsNaN(prevY) && y - prevY > Math.Max(size, prevSize) * 2.0) result.Add(""); // paragraph gap
                    result.Add(text);
                    prevY = y;
                    prevSize = size;
                }
            }
            return result;
        }

        private static Glyph Rotate(Glyph g, int dir)
        {
            // Rotate the glyph so its direction becomes left-to-right.
            Func<double, double, double[]> rot;
            switch (dir)
            {
                case 90: rot = (x, y) => new[] { y, -x }; break;
                case 180: rot = (x, y) => new[] { -x, -y }; break;
                case 270: rot = (x, y) => new[] { -y, x }; break;
                default: return g;
            }
            var a = rot(g.X, g.Y);
            var b = rot(g.EndX, g.EndY);
            return new Glyph { Text = g.Text, X = a[0], Y = a[1], EndX = b[0], EndY = b[1], Size = g.Size };
        }

        // ---------------------------------------------------------------- images

        /// <summary>
        /// Composites every image on the page into one greyscale picture of the displayed page.
        /// A single full-page scan is returned at its own resolution (no resampling).
        /// Returns null if the page has no images.
        /// </summary>
        public GrayImage RenderImages(double dpi, List<string> warnings)
        {
            if (_images.Count == 0) return null;

            double scale = dpi / 72.0;
            int pageW = Math.Max(1, (int)Math.Round(DisplayWidth * scale));
            int pageH = Math.Max(1, (int)Math.Round(DisplayHeight * scale));

            var decoded = new List<KeyValuePair<GrayImage, PointF[]>>();
            foreach (var item in _images)
            {
                GrayImage img;
                try
                {
                    img = PdfImageDecoder.Decode(_page.Document, item.Dict, item.Raw, item.Resources);
                }
                catch (Exception ex)
                {
                    warnings.Add("Image skipped: " + ex.Message);
                    continue;
                }
                // Image space: unit square, image row 0 at the top (y = 1).
                var pts = new[] { Corner(item.Ctm, 0, 1, scale), Corner(item.Ctm, 1, 1, scale), Corner(item.Ctm, 0, 0, scale) };
                decoded.Add(new KeyValuePair<GrayImage, PointF[]>(img, pts));
            }
            if (decoded.Count == 0) return null;

            if (decoded.Count == 1)
            {
                var only = decoded[0];
                GrayImage native = TryNativeOrientation(only.Key, only.Value, pageW, pageH);
                if (native != null) return native;
            }

            // General case: draw each image with its transform, keep the darkest value (ink wins).
            var canvas = new GrayImage(pageW, pageH);
            for (int i = 0; i < canvas.Data.Length; i++) canvas.Data[i] = 255;
            foreach (var kv in decoded)
            {
                var pts = kv.Value;
                // Skip images that are tiny on the page (bullets, logos' fragments).
                double w = Dist(pts[0], pts[1]), h = Dist(pts[0], pts[2]);
                if (w < 3 || h < 3) continue;
                using (var layer = new Bitmap(pageW, pageH, PixelFormat.Format24bppRgb))
                using (var src = kv.Key.ToBitmap())
                {
                    using (var g = Graphics.FromImage(layer))
                    {
                        g.Clear(Color.White);
                        g.InterpolationMode = InterpolationMode.HighQualityBilinear;
                        g.PixelOffsetMode = PixelOffsetMode.Half;
                        using (var attrs = new ImageAttributes())
                        {
                            attrs.SetWrapMode(WrapMode.TileFlipXY); // avoids dark fringes at image edges
                            g.DrawImage(src, pts, new RectangleF(0, 0, src.Width, src.Height), GraphicsUnit.Pixel, attrs);
                        }
                    }
                    var gl = GrayImage.FromBitmap(layer);
                    for (int i = 0; i < canvas.Data.Length; i++)
                    {
                        if (gl.Data[i] < canvas.Data[i]) canvas.Data[i] = gl.Data[i];
                    }
                }
            }
            return canvas;
        }

        private PointF Corner(Matrix ctm, double ux, double uy, double scale)
        {
            double x, y, dx, dy;
            ctm.Transform(ux, uy, out x, out y);
            ToDisplay(x, y, out dx, out dy);
            return new PointF((float)(dx * scale), (float)(dy * scale));
        }

        private static double Dist(PointF a, PointF b)
        {
            double dx = a.X - b.X, dy = a.Y - b.Y;
            return Math.Sqrt(dx * dx + dy * dy);
        }

        /// <summary>
        /// If one image covers most of the page and is axis-aligned, return it at native resolution,
        /// turned/flipped to match how the page is displayed.
        /// </summary>
        private static GrayImage TryNativeOrientation(GrayImage img, PointF[] pts, int pageW, int pageH)
        {
            float xDirX = pts[1].X - pts[0].X, xDirY = pts[1].Y - pts[0].Y; // image +x on the page
            float yDirX = pts[2].X - pts[0].X, yDirY = pts[2].Y - pts[0].Y; // image +y (down) on the page
            double area = Math.Abs(xDirX * yDirY - xDirY * yDirX);
            if (area < 0.8 * pageW * pageH) return null;

            int ax = AxisOf(xDirX, xDirY), ay = AxisOf(yDirX, yDirY);
            if (ax < 0 || ay < 0 || ax % 2 == ay % 2) return null; // not axis aligned

            // Axis codes: 0 = +x (right), 1 = +y (down), 2 = -x, 3 = -y.
            bool swap = ax % 2 == 1;
            int outW = swap ? img.Height : img.Width;
            int outH = swap ? img.Width : img.Height;
            var result = new GrayImage(outW, outH);
            for (int y = 0; y < img.Height; y++)
            {
                for (int x = 0; x < img.Width; x++)
                {
                    int px = 0, py = 0;
                    Place(ax, x, ref px, ref py, outW, outH);
                    Place(ay, y, ref px, ref py, outW, outH);
                    result.Data[py * outW + px] = img.Data[y * img.Width + x];
                }
            }
            return result;
        }

        private static int AxisOf(float dx, float dy)
        {
            double len = Math.Sqrt(dx * dx + dy * dy);
            if (len < 1e-6) return -1;
            if (Math.Abs(dy) < len * 0.02) return dx > 0 ? 0 : 2;
            if (Math.Abs(dx) < len * 0.02) return dy > 0 ? 1 : 3;
            return -1;
        }

        private static void Place(int axis, int v, ref int px, ref int py, int outW, int outH)
        {
            switch (axis)
            {
                case 0: px = v; break;
                case 1: py = v; break;
                case 2: px = outW - 1 - v; break;
                case 3: py = outH - 1 - v; break;
            }
        }
    }
}
