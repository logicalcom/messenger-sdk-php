using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;

namespace OcrScanner
{
    public enum TextSource
    {
        /// <summary>Text read directly from a digital PDF (exact; no OCR needed).</summary>
        PdfTextLayer,
        /// <summary>Text recognised from pixels by the neural network.</summary>
        Ocr
    }

    /// <summary>Pixel rectangle on the page image.</summary>
    public struct Box
    {
        public int X, Y, Width, Height;

        public Box(int x, int y, int width, int height)
        {
            X = x; Y = y; Width = width; Height = height;
        }
    }

    public sealed class OcrWord
    {
        public string Text;
        /// <summary>0..1: the network's average certainty for the characters of this word.</summary>
        public double Confidence;
        public Box Box;
    }

    public sealed class OcrLine
    {
        public List<OcrWord> Words = new List<OcrWord>();
        public Box Box;

        public string Text { get { return string.Join(" ", Words.Select(w => w.Text)); } }

        public double Confidence
        {
            get { return Words.Count == 0 ? 0 : Words.Average(w => w.Confidence); }
        }
    }

    public sealed class OcrPage
    {
        public int PageNumber;
        public TextSource Source;
        public int ImageWidth;
        public int ImageHeight;
        public double SkewDegrees;
        public List<OcrLine> Lines = new List<OcrLine>();
        /// <summary>Plain text lines for pages read from a PDF text layer.</summary>
        public List<string> TextLayerLines;
        public List<string> Warnings = new List<string>();

        public string Text
        {
            get
            {
                if (TextLayerLines != null) return string.Join("\n", TextLayerLines);
                return string.Join("\n", Lines.Select(l => l.Text));
            }
        }

        public double? Confidence
        {
            get
            {
                if (Source == TextSource.PdfTextLayer) return null;
                var words = Lines.SelectMany(l => l.Words).ToList();
                return words.Count == 0 ? (double?)null : words.Average(w => w.Confidence);
            }
        }
    }

    public sealed class OcrDocument
    {
        public string FilePath;
        public List<OcrPage> Pages = new List<OcrPage>();
        public string Error;

        public string Text
        {
            get { return string.Join("\n\n", Pages.Select(p => p.Text)); }
        }

        /// <summary>Full result as JSON (pages, lines, words, confidences, boxes).</summary>
        public string ToJson()
        {
            var j = new JsonWriter();
            j.BeginObject();
            j.Property("file", FilePath);
            if (Error != null) j.Property("error", Error);
            j.Name("pages");
            j.BeginArray();
            foreach (var p in Pages)
            {
                j.BeginObject();
                j.Property("page", p.PageNumber);
                j.Property("source", p.Source == TextSource.Ocr ? "ocr" : "pdf-text");
                if (p.Source == TextSource.Ocr)
                {
                    j.Property("width", p.ImageWidth);
                    j.Property("height", p.ImageHeight);
                    j.Property("skewDegrees", p.SkewDegrees);
                }
                if (p.Confidence.HasValue) j.Property("confidence", p.Confidence.Value);
                j.Property("text", p.Text);
                if (p.Warnings.Count > 0)
                {
                    j.Name("warnings");
                    j.BeginArray();
                    foreach (var w in p.Warnings) j.Value(w);
                    j.EndArray();
                }
                if (p.Source == TextSource.Ocr)
                {
                    j.Name("lines");
                    j.BeginArray();
                    foreach (var line in p.Lines)
                    {
                        j.BeginObject();
                        j.Property("text", line.Text);
                        j.Property("confidence", line.Confidence);
                        WriteBox(j, line.Box);
                        j.Name("words");
                        j.BeginArray();
                        foreach (var w in line.Words)
                        {
                            j.BeginObject();
                            j.Property("text", w.Text);
                            j.Property("confidence", w.Confidence);
                            WriteBox(j, w.Box);
                            j.EndObject();
                        }
                        j.EndArray();
                        j.EndObject();
                    }
                    j.EndArray();
                }
                j.EndObject();
            }
            j.EndArray();
            j.EndObject();
            return j.ToString();
        }

        private static void WriteBox(JsonWriter j, Box b)
        {
            j.Name("box");
            j.BeginArray();
            j.Value(b.X);
            j.Value(b.Y);
            j.Value(b.Width);
            j.Value(b.Height);
            j.EndArray();
        }
    }

    /// <summary>Minimal JSON writer (no external libraries).</summary>
    public sealed class JsonWriter
    {
        private readonly StringBuilder _sb = new StringBuilder();
        private readonly Stack<bool> _first = new Stack<bool>();
        private bool _afterName;

        public void BeginObject() { Separator(); _sb.Append('{'); _first.Push(true); }
        public void EndObject() { _first.Pop(); _sb.Append('}'); }
        public void BeginArray() { Separator(); _sb.Append('['); _first.Push(true); }
        public void EndArray() { _first.Pop(); _sb.Append(']'); }

        public void Name(string name)
        {
            Separator();
            WriteString(name);
            _sb.Append(':');
            _afterName = true;
        }

        public void Value(string s) { Separator(); if (s == null) _sb.Append("null"); else WriteString(s); }
        public void Value(int v) { Separator(); _sb.Append(v.ToString(CultureInfo.InvariantCulture)); }
        public void Value(double v) { Separator(); _sb.Append(System.Math.Round(v, 4).ToString("0.####", CultureInfo.InvariantCulture)); }

        public void Property(string name, string value) { Name(name); Value(value); }
        public void Property(string name, int value) { Name(name); Value(value); }
        public void Property(string name, double value) { Name(name); Value(value); }

        private void Separator()
        {
            if (_afterName)
            {
                _afterName = false;
                return;
            }
            if (_first.Count == 0) return;
            if (_first.Peek())
            {
                _first.Pop();
                _first.Push(false);
            }
            else
            {
                _sb.Append(',');
            }
        }

        private void WriteString(string s)
        {
            _sb.Append('"');
            foreach (char c in s)
            {
                switch (c)
                {
                    case '"': _sb.Append("\\\""); break;
                    case '\\': _sb.Append("\\\\"); break;
                    case '\n': _sb.Append("\\n"); break;
                    case '\r': _sb.Append("\\r"); break;
                    case '\t': _sb.Append("\\t"); break;
                    default:
                        if (c < 0x20) _sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                        else _sb.Append(c);
                        break;
                }
            }
            _sb.Append('"');
        }

        public override string ToString() { return _sb.ToString(); }
    }
}
