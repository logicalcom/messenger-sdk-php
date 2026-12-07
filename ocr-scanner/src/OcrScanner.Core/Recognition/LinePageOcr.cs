using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using OcrScanner.Address;
using OcrScanner.Imaging;
using OcrScanner.Layout;
using OcrScanner.NeuralNet;

namespace OcrScanner.Recognition
{
    /// <summary>One line as read by the line model, with what is needed to re-score other readings.</summary>
    public sealed class LineReading
    {
        public OcrLine Line;
        public float[] LogProbs;     // Columns x Classes
        public int Columns;
        public int Classes;
        public LineDecoding Decoding;
        public double CharHeight;
        public List<WordSpan> Words = new List<WordSpan>();

        public sealed class WordSpan
        {
            public string Text;
            public int StartColumn, EndColumn;  // inclusive
            public int FirstChar, LastChar;     // indexes into Decoding.Text
        }
    }

    /// <summary>
    /// Reads a page (an envelope) with the line model: clean-up, find lines, split them where
    /// there are big gaps (stamps, return addresses and the main address often share a row),
    /// read each piece as a whole, then look for a UK address.
    /// </summary>
    public sealed class LinePageOcr
    {
        private readonly LineNet _net;
        private readonly PreprocessOptions _options;
        private readonly AddressMatcher _address;

        /// <summary>Pieces of a line further apart than this many character heights are read separately.</summary>
        public double SplitGap = 2.5;

        private static readonly bool Timing = Environment.GetEnvironmentVariable("OCR_TIMING") == "1";

        public LinePageOcr(LineNet net, PreprocessOptions options, UkPostcodes postcodes)
        {
            _net = net;
            _options = options ?? new PreprocessOptions();
            _address = postcodes != null ? new AddressMatcher(postcodes) : null;
        }

        public OcrPage Recognize(GrayImage image, int pageNumber)
        {
            List<LineReading> readings;
            var page = RecognizeOnce(image, pageNumber, out readings);
            if (_options.AutoRotate && (page.Address == null || page.Address.Postcode == null) && Score(page) < 0.8)
            {
                for (int turns = 1; turns <= 3; turns++)
                {
                    List<LineReading> r2;
                    var candidate = RecognizeOnce(image.RotateQuarterTurns(turns), pageNumber, out r2);
                    bool better = (candidate.Address != null && candidate.Address.Postcode != null && (page.Address == null || page.Address.Postcode == null))
                                  || Score(candidate) > Score(page) + 0.1;
                    if (better)
                    {
                        page = candidate;
                        page.Warnings.Add("Image was turned " + (turns * 90) + " degrees clockwise to read it.");
                    }
                }
            }
            return page;
        }

        private static double Score(OcrPage page)
        {
            var words = page.Lines.SelectMany(l => l.Words).Where(w => w.Text.Length > 1).ToList();
            return words.Count == 0 ? 0 : words.Average(w => w.Confidence);
        }

        private OcrPage RecognizeOnce(GrayImage image, int pageNumber, out List<LineReading> readings)
        {
            var page = new OcrPage { PageNumber = pageNumber };
            var sw = System.Diagnostics.Stopwatch.StartNew();
            PreprocessResult pre = Preprocessor.Run(image, _options);
            page.ImageWidth = pre.Gray.Width;
            page.ImageHeight = pre.Gray.Height;
            page.SkewDegrees = pre.SkewDegrees;

            long tPre = sw.ElapsedMilliseconds;
            var map = ComponentMap.Build(pre.Mask, pre.Gray.Width, pre.Gray.Height);
            double typical;
            List<TextLine> lines = LineFinder.Find(map, out typical);
            if (typical > 0 && typical < 8)
                page.Warnings.Add("Text is very small in this image (about " + (int)typical + " px high).");

            var pieces = new List<KeyValuePair<List<Component>, double>>();
            foreach (var line in lines) pieces.AddRange(Split(line));
            // Longest first, so one long line doesn't start last and hold everything up.
            var order = Enumerable.Range(0, pieces.Count)
                .OrderByDescending(k => pieces[k].Key.Max(c => c.Right) - pieces[k].Key.Min(c => c.Left)).ToArray();

            long tLayout = sw.ElapsedMilliseconds;
            var results = new LineReading[pieces.Count];
            Parallel.For(0, pieces.Count, () => _net.CreateWorkspace(), (i, state, ws) =>
            {
                int k = order[i];
                results[k] = Read(pre.Gray, map, pieces[k].Key, pieces[k].Value, ws);
                return ws;
            }, ws => { });

            readings = results.Where(r => r != null && r.Line.Words.Count > 0).ToList();
            if (Environment.GetEnvironmentVariable("OCR_DUMP_PIECES") == "1")
                for (int k = 0; k < pieces.Count; k++)
                {
                    var c = pieces[k].Key; var r = results[k];
                    int l = c.Min(x => x.Left), t = c.Min(x => x.Top), rr = c.Max(x => x.Right), bb = c.Max(x => x.Bottom);
                    long ink = c.Sum(x => (long)x.Area);
                    Console.Error.WriteLine(string.Format("piece {0},{1} {2}x{3} h{4:0} comps {5} ink {6:0.00} | {7} | {8:0.00}", l, t, rr - l + 1, bb - t + 1, pieces[k].Value, c.Count,
                        ink / (double)((rr - l + 1) * (bb - t + 1)), r == null ? "(null)" : r.Line.Text, r == null || r.Line.Words.Count == 0 ? 0 : r.Line.Confidence));
                }
            page.Lines = readings.Select(r => r.Line).ToList();
            long tRead = sw.ElapsedMilliseconds;
            if (_address != null) page.Address = _address.Find(readings, page.ImageWidth, page.ImageHeight);
            if (Timing) Console.Error.WriteLine("timing: preprocess " + tPre + " layout " + (tLayout - tPre) + " read " + (tRead - tLayout) +
                " (" + pieces.Count + " pieces) address " + (sw.ElapsedMilliseconds - tRead) + " ms, image " + pre.Gray.Width + "x" + pre.Gray.Height);
            return page;
        }

        /// <summary>Splits a line where there is a gap of more than <see cref="SplitGap"/> character heights.</summary>
        private IEnumerable<KeyValuePair<List<Component>, double>> Split(TextLine line)
        {
            double h = line.CharHeight > 0 ? line.CharHeight : line.Bottom - line.Top + 1;
            var comps = line.Components.OrderBy(c => c.Left).ToList();
            var current = new List<Component>();
            int right = int.MinValue;
            foreach (var c in comps)
            {
                if (current.Count > 0 && c.Left - right > SplitGap * h)
                {
                    yield return new KeyValuePair<List<Component>, double>(current, h);
                    current = new List<Component>();
                    right = int.MinValue;
                }
                current.Add(c);
                right = Math.Max(right, c.Right);
            }
            if (current.Count > 0) yield return new KeyValuePair<List<Component>, double>(current, h);
        }

        private LineReading Read(GrayImage gray, ComponentMap map, List<Component> comps, double charHeight, LineNet.Workspace ws)
        {
            int left = comps.Min(c => c.Left), right = comps.Max(c => c.Right);
            int top = comps.Min(c => c.Top), bottom = comps.Max(c => c.Bottom);
            int pad = 2;
            left = Math.Max(0, left - pad); top = Math.Max(0, top - pad);
            right = Math.Min(gray.Width - 1, right + pad); bottom = Math.Min(gray.Height - 1, bottom + pad);
            int w = right - left + 1, h = bottom - top + 1;
            if (w < 3 || h < 3) return null;

            var ids = new HashSet<int>(comps.Select(c => c.Id));
            float[] ink = LineImage.InkFromPage(gray, map, ids, left, top, w, h);
            var prep = LineImage.Prepare(ink, w, h, _net.Downsample, left);
            if (prep == null || prep.Width > 6000) return null;

            _net.Forward(prep.Pixels, prep.Width, ws);
            var dec = _net.Decode(ws);
            var reading = new LineReading
            {
                Columns = ws.Columns,
                Classes = _net.Classes,
                LogProbs = new float[ws.Columns * _net.Classes],
                Decoding = dec,
                CharHeight = charHeight
            };
            Array.Copy(ws.LogProbs, reading.LogProbs, reading.LogProbs.Length);

            var line = new OcrLine { Box = new Box(left, top, w, h) };
            double colToPage = _net.Downsample * prep.PageScale;
            string text = dec.Text;
            int i = 0;
            while (i < text.Length)
            {
                while (i < text.Length && text[i] == ' ') i++;
                if (i >= text.Length) break;
                int j = i;
                while (j + 1 < text.Length && text[j + 1] != ' ') j++;
                var span = new LineReading.WordSpan
                {
                    Text = text.Substring(i, j - i + 1),
                    FirstChar = i,
                    LastChar = j,
                    StartColumn = dec.StartColumns[i],
                    EndColumn = dec.EndColumns[j]
                };
                reading.Words.Add(span);
                int x0 = (int)Math.Round(prep.PageLeft + span.StartColumn * colToPage);
                int x1 = (int)Math.Round(prep.PageLeft + (span.EndColumn + 1) * colToPage);
                x0 = Math.Max(left, Math.Min(right, x0));
                x1 = Math.Max(x0 + 1, Math.Min(right + 1, x1));
                double conf = 0;
                for (int k = i; k <= j; k++) conf += dec.Confidences[k];
                line.Words.Add(new OcrWord
                {
                    Text = span.Text,
                    Confidence = conf / (j - i + 1),
                    Box = new Box(x0, top, x1 - x0, h)
                });
                i = j + 1;
            }
            reading.Line = line;
            return reading;
        }
    }
}
