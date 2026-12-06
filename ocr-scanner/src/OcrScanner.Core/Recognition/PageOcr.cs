using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Threading;
using System.Linq;
using System.Threading.Tasks;
using OcrScanner.Imaging;
using OcrScanner.Layout;

namespace OcrScanner.Recognition
{
    /// <summary>Runs the full OCR pipeline on one page image.</summary>
    public sealed class PageOcr
    {
        private readonly LineRecognizer _lines;
        private readonly PreprocessOptions _options;

        public PageOcr(CharClassifier classifier, PreprocessOptions options, WordList words = null)
        {
            _lines = new LineRecognizer(classifier) { Words = words };
            _options = options ?? new PreprocessOptions();
        }

        public OcrPage Recognize(GrayImage image, int pageNumber)
        {
            OcrPage page = RecognizeOnce(image, pageNumber);
            if (!_options.AutoRotate || Score(page) >= 0.85) return page;

            // Low confidence: the page may be upside down or sideways. Keep the best-reading turn.
            int bestTurns = 0;
            for (int turns = 1; turns <= 3; turns++)
            {
                OcrPage candidate = RecognizeOnce(image.RotateQuarterTurns(turns), pageNumber);
                if (Score(candidate) > Score(page) + 0.05)
                {
                    page = candidate;
                    bestTurns = turns;
                }
            }
            if (bestTurns != 0) page.Warnings.Add("Page was turned " + (bestTurns * 90) + " degrees clockwise to read it.");
            return page;
        }

        /// <summary>Mean word confidence, slightly favouring readings that find more words.</summary>
        private static double Score(OcrPage page)
        {
            var words = page.Lines.SelectMany(l => l.Words).ToList();
            if (words.Count == 0) return 0;
            return words.Average(w => w.Confidence) * Math.Min(1.0, 0.9 + words.Count / 200.0);
        }

        private OcrPage RecognizeOnce(GrayImage image, int pageNumber)
        {
            var page = new OcrPage { PageNumber = pageNumber, Source = TextSource.Ocr };
            PreprocessResult pre = Preprocessor.Run(image, _options);
            page.ImageWidth = pre.Gray.Width;
            page.ImageHeight = pre.Gray.Height;
            page.SkewDegrees = pre.SkewDegrees;

            var map = ComponentMap.Build(pre.Mask, pre.Gray.Width, pre.Gray.Height);
            double typical;
            List<TextLine> lines = LineFinder.Find(map, out typical);

            if (typical > 0 && typical < 8)
            {
                page.Warnings.Add("Text is very small in this image (about " + (int)typical +
                                  " px high); scan at 300 DPI or higher for better results.");
            }

            if (_options.DebugFolder != null) SaveDebugImage(pre, lines, pageNumber);

            var results = new OcrLine[lines.Count];
            Parallel.For(0, lines.Count, i =>
            {
                results[i] = _lines.Recognize(lines[i], map);
            });
            page.Lines = results.Where(r => r != null && r.Words.Count > 0).ToList();
            return page;
        }

        private int _debugCounter;

        /// <summary>Saves the binarised page with line boxes (red) and component boxes (green).</summary>
        private void SaveDebugImage(PreprocessResult pre, List<TextLine> lines, int pageNumber)
        {
            Directory.CreateDirectory(_options.DebugFolder);
            int w = pre.Gray.Width, h = pre.Gray.Height;
            using (var bmp = new Bitmap(w, h, PixelFormat.Format24bppRgb))
            {
                var gray = new GrayImage(w, h);
                for (int i = 0; i < gray.Data.Length; i++) gray.Data[i] = pre.Mask[i] != 0 ? (byte)0 : (byte)255;
                using (var src = gray.ToBitmap())
                using (var g = Graphics.FromImage(bmp))
                using (var red = new Pen(Color.Red, 2))
                using (var green = new Pen(Color.LimeGreen, 1))
                {
                    g.DrawImage(src, 0, 0, w, h);
                    foreach (var line in lines)
                    {
                        foreach (var c in line.Components) g.DrawRectangle(green, c.Left, c.Top, c.Width, c.Height);
                        g.DrawRectangle(red, line.Left - 2, line.Top - 2, line.Right - line.Left + 4, line.Bottom - line.Top + 4);
                    }
                }
                int n = Interlocked.Increment(ref _debugCounter);
                bmp.Save(Path.Combine(_options.DebugFolder, "page" + pageNumber + "-" + n + ".png"), ImageFormat.Png);
            }
        }
    }
}
