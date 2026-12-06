using System;
using System.Collections.Generic;

namespace OcrScanner.Pdf
{
    /// <summary>2D affine matrix in PDF convention: [x y 1] x [a b 0; c d 0; e f 1].</summary>
    public struct Matrix
    {
        public double A, B, C, D, E, F;

        public Matrix(double a, double b, double c, double d, double e, double f)
        {
            A = a; B = b; C = c; D = d; E = e; F = f;
        }

        public static readonly Matrix Identity = new Matrix(1, 0, 0, 1, 0, 0);

        /// <summary>this x other (apply this first, then other).</summary>
        public Matrix Multiply(Matrix o)
        {
            return new Matrix(
                A * o.A + B * o.C, A * o.B + B * o.D,
                C * o.A + D * o.C, C * o.B + D * o.D,
                E * o.A + F * o.C + o.E, E * o.B + F * o.D + o.F);
        }

        public void Transform(double x, double y, out double tx, out double ty)
        {
            tx = x * A + y * C + E;
            ty = x * B + y * D + F;
        }
    }

    /// <summary>Receives what a page draws.</summary>
    public interface IContentListener
    {
        /// <summary>An image is painted into the unit square transformed by <paramref name="ctm"/>.</summary>
        void OnImage(PdfDictionary imageDict, byte[] rawData, PdfDictionary resources, Matrix ctm);

        /// <summary>A character is shown. Positions are in default user space (points).</summary>
        void OnGlyph(string text, double x, double y, double endX, double endY, double fontSize, bool mapped);
    }

    /// <summary>Interprets page content streams: graphics state, text state, images and form XObjects.</summary>
    public sealed class PdfContentProcessor
    {
        private readonly PdfDocument _doc;
        private readonly IContentListener _listener;
        private readonly Dictionary<object, PdfFont> _fontCache = new Dictionary<object, PdfFont>();
        private int _formDepth;

        private sealed class State
        {
            public Matrix Ctm = Matrix.Identity;
            public PdfFont Font;
            public double FontSize = 12;
            public double CharSpacing, WordSpacing, Leading, Rise;
            public double HScale = 1;
            public int RenderMode;

            public State Clone()
            {
                return (State)MemberwiseClone();
            }
        }

        public PdfContentProcessor(PdfDocument doc, IContentListener listener)
        {
            _doc = doc;
            _listener = listener;
        }

        public void ProcessPage(PdfPage page)
        {
            Process(page.GetContent(), page.Resources, Matrix.Identity);
        }

        private void Process(byte[] content, PdfDictionary resources, Matrix ctm)
        {
            var lexer = new PdfLexer(content) { ParseReferences = false };
            var operands = new List<object>();
            var stack = new Stack<State>();
            var gs = new State { Ctm = ctm };
            Matrix tm = Matrix.Identity, tlm = Matrix.Identity;

            object token;
            while (lexer.TryReadObject(out token))
            {
                var op = token as PdfOperator;
                if (op == null)
                {
                    operands.Add(token);
                    continue;
                }

                try
                {
                    switch (op.Name)
                    {
                        case "q":
                            stack.Push(gs.Clone());
                            break;
                        case "Q":
                            if (stack.Count > 0) gs = stack.Pop();
                            break;
                        case "cm":
                            if (operands.Count >= 6) gs.Ctm = ToMatrix(operands, operands.Count - 6).Multiply(gs.Ctm);
                            break;
                        case "BT":
                            tm = tlm = Matrix.Identity;
                            break;
                        case "Tf":
                            if (operands.Count >= 2)
                            {
                                gs.Font = LoadFont(resources, PdfValue.NameOf(operands[operands.Count - 2]));
                                gs.FontSize = PdfValue.ToDouble(operands[operands.Count - 1], 12);
                            }
                            break;
                        case "Tc": gs.CharSpacing = Num(operands, 0); break;
                        case "Tw": gs.WordSpacing = Num(operands, 0); break;
                        case "Tz": gs.HScale = Num(operands, 100) / 100.0; break;
                        case "TL": gs.Leading = Num(operands, 0); break;
                        case "Ts": gs.Rise = Num(operands, 0); break;
                        case "Tr": gs.RenderMode = (int)Num(operands, 0); break;
                        case "Td":
                        case "TD":
                            if (operands.Count >= 2)
                            {
                                double tx = PdfValue.ToDouble(operands[operands.Count - 2]);
                                double ty = PdfValue.ToDouble(operands[operands.Count - 1]);
                                if (op.Name == "TD") gs.Leading = -ty;
                                tlm = new Matrix(1, 0, 0, 1, tx, ty).Multiply(tlm);
                                tm = tlm;
                            }
                            break;
                        case "Tm":
                            if (operands.Count >= 6)
                            {
                                tlm = ToMatrix(operands, operands.Count - 6);
                                tm = tlm;
                            }
                            break;
                        case "T*":
                            tlm = new Matrix(1, 0, 0, 1, 0, -gs.Leading).Multiply(tlm);
                            tm = tlm;
                            break;
                        case "Tj":
                            if (operands.Count >= 1) ShowText(operands[operands.Count - 1] as PdfString, gs, ref tm);
                            break;
                        case "'":
                            tlm = new Matrix(1, 0, 0, 1, 0, -gs.Leading).Multiply(tlm);
                            tm = tlm;
                            if (operands.Count >= 1) ShowText(operands[operands.Count - 1] as PdfString, gs, ref tm);
                            break;
                        case "\"":
                            if (operands.Count >= 3)
                            {
                                gs.WordSpacing = PdfValue.ToDouble(operands[operands.Count - 3]);
                                gs.CharSpacing = PdfValue.ToDouble(operands[operands.Count - 2]);
                                tlm = new Matrix(1, 0, 0, 1, 0, -gs.Leading).Multiply(tlm);
                                tm = tlm;
                                ShowText(operands[operands.Count - 1] as PdfString, gs, ref tm);
                            }
                            break;
                        case "TJ":
                            var arr = operands.Count >= 1 ? operands[operands.Count - 1] as PdfArray : null;
                            if (arr != null)
                            {
                                foreach (object item in arr)
                                {
                                    if (item is PdfString) ShowText((PdfString)item, gs, ref tm);
                                    else if (item is double)
                                    {
                                        double adj = -(double)item / 1000.0 * gs.FontSize * gs.HScale;
                                        tm = new Matrix(1, 0, 0, 1, adj, 0).Multiply(tm);
                                    }
                                }
                            }
                            break;
                        case "Do":
                            if (operands.Count >= 1) DoXObject(resources, PdfValue.NameOf(operands[operands.Count - 1]), gs.Ctm);
                            break;
                        case "BI":
                            ReadInlineImage(lexer, resources, gs.Ctm);
                            break;
                    }
                }
                catch (Exception)
                {
                    // One bad operator should not lose the rest of the page.
                }
                operands.Clear();
            }
        }

        private static double Num(List<object> operands, double fallback)
        {
            return operands.Count > 0 ? PdfValue.ToDouble(operands[operands.Count - 1], fallback) : fallback;
        }

        private static Matrix ToMatrix(List<object> o, int start)
        {
            return new Matrix(
                PdfValue.ToDouble(o[start]), PdfValue.ToDouble(o[start + 1]),
                PdfValue.ToDouble(o[start + 2]), PdfValue.ToDouble(o[start + 3]),
                PdfValue.ToDouble(o[start + 4]), PdfValue.ToDouble(o[start + 5]));
        }

        private PdfFont LoadFont(PdfDictionary resources, string name)
        {
            if (name == null) return null;
            var fonts = _doc.ResolveDict(resources.Get("Font"));
            if (fonts == null) return null;
            object fontRef = fonts.Get(name);
            if (fontRef == null) return null;
            object key = fontRef is PdfRef ? fontRef : (object)(name + "@" + resources.GetHashCode());
            PdfFont font;
            if (_fontCache.TryGetValue(key, out font)) return font;
            var dict = _doc.ResolveDict(fontRef);
            font = dict == null ? null : new PdfFont(_doc, dict);
            _fontCache[key] = font;
            return font;
        }

        private void ShowText(PdfString str, State gs, ref Matrix tm)
        {
            if (str == null || gs.Font == null) return;
            foreach (PdfGlyphCode g in gs.Font.Decode(str.Bytes))
            {
                // Text rendering matrix: [Tfs*Th 0 0 Tfs 0 Trise] x Tm x CTM.
                var trm = new Matrix(gs.FontSize * gs.HScale, 0, 0, gs.FontSize, 0, gs.Rise).Multiply(tm).Multiply(gs.Ctm);
                double x, y;
                trm.Transform(0, 0, out x, out y);

                double tx = (g.Width / 1000.0 * gs.FontSize + gs.CharSpacing
                    + (g.ByteLength == 1 && g.Code == 32 ? gs.WordSpacing : 0)) * gs.HScale;
                tm = new Matrix(1, 0, 0, 1, tx, 0).Multiply(tm);

                var endTrm = new Matrix(gs.FontSize * gs.HScale, 0, 0, gs.FontSize, 0, gs.Rise).Multiply(tm).Multiply(gs.Ctm);
                double ex, ey;
                endTrm.Transform(0, 0, out ex, out ey);

                double size = Math.Sqrt(trm.C * trm.C + trm.D * trm.D);
                // Render mode 3 is invisible text (e.g. an OCR layer over a scan) - still useful text.
                _listener.OnGlyph(g.Text, x, y, ex, ey, size, g.Text != null);
            }
        }

        private void DoXObject(PdfDictionary resources, string name, Matrix ctm)
        {
            if (name == null) return;
            var xobjects = _doc.ResolveDict(resources.Get("XObject"));
            if (xobjects == null) return;
            var stream = _doc.Resolve(xobjects.Get(name)) as PdfStream;
            if (stream == null) return;
            string subtype = PdfValue.NameOf(stream.Dictionary.Get("Subtype"));
            if (subtype == "Image")
            {
                _listener.OnImage(stream.Dictionary, stream.RawData, resources, ctm);
            }
            else if (subtype == "Form" && _formDepth < 12)
            {
                var m = Matrix.Identity;
                var arr = _doc.Resolve(stream.Dictionary.Get("Matrix")) as PdfArray;
                if (arr != null && arr.Count >= 6)
                {
                    var list = new List<object>();
                    foreach (object o in arr) list.Add(_doc.Resolve(o));
                    m = ToMatrix(list, 0);
                }
                var formRes = _doc.ResolveDict(stream.Dictionary.Get("Resources")) ?? resources;
                _formDepth++;
                try
                {
                    Process(_doc.DecodeStream(stream).Data, formRes, m.Multiply(ctm));
                }
                finally
                {
                    _formDepth--;
                }
            }
        }

        private static readonly Dictionary<string, string> InlineKeys = new Dictionary<string, string>
        {
            { "BPC", "BitsPerComponent" }, { "CS", "ColorSpace" }, { "D", "Decode" }, { "DP", "DecodeParms" },
            { "F", "Filter" }, { "H", "Height" }, { "IM", "ImageMask" }, { "I", "Interpolate" }, { "W", "Width" }, { "L", "Length" }
        };

        private static readonly Dictionary<string, string> InlineNames = new Dictionary<string, string>
        {
            { "G", "DeviceGray" }, { "RGB", "DeviceRGB" }, { "CMYK", "DeviceCMYK" }, { "I", "Indexed" },
            { "AHx", "ASCIIHexDecode" }, { "A85", "ASCII85Decode" }, { "LZW", "LZWDecode" }, { "Fl", "FlateDecode" },
            { "RL", "RunLengthDecode" }, { "CCF", "CCITTFaxDecode" }, { "DCT", "DCTDecode" }
        };

        private void ReadInlineImage(PdfLexer lexer, PdfDictionary resources, Matrix ctm)
        {
            var dict = new PdfDictionary();
            while (true)
            {
                object key;
                if (!lexer.TryReadObject(out key)) return;
                var op = key as PdfOperator;
                if (op != null && op.Name == "ID") break;
                var name = key as PdfName;
                if (name == null) continue;
                object value;
                if (!lexer.TryReadObject(out value)) return;
                string k;
                if (!InlineKeys.TryGetValue(name.Value, out k)) k = name.Value;
                dict[k] = ExpandInlineName(value);
            }

            // One whitespace byte follows ID.
            lexer.Position++;
            byte[] data = lexer.Data;
            int start = lexer.Position;
            int end = -1;

            int length = PdfValue.ToInt(dict.Get("Length"), -1);
            if (length < 0 && dict.Get("Filter") == null)
            {
                // Unfiltered: size is known exactly.
                int w = PdfValue.ToInt(dict.Get("Width")), h = PdfValue.ToInt(dict.Get("Height"));
                bool mask = dict.Get("ImageMask") is bool && (bool)dict.Get("ImageMask");
                int bpc = mask ? 1 : PdfValue.ToInt(dict.Get("BitsPerComponent"), 8);
                int comps = mask ? 1 : InlineComponents(dict.Get("ColorSpace"), resources);
                length = h * ((w * comps * bpc + 7) / 8);
            }
            if (length >= 0 && start + length <= lexer.End)
            {
                end = start + length;
            }
            else
            {
                // Search for whitespace + "EI" + whitespace/end.
                for (int i = start; i + 1 < lexer.End; i++)
                {
                    if (data[i] == 'E' && data[i + 1] == 'I' && i > start && PdfLexer.IsWhitespace(data[i - 1]) &&
                        (i + 2 >= lexer.End || PdfLexer.IsWhitespace(data[i + 2]) || PdfLexer.IsDelimiter(data[i + 2])))
                    {
                        end = i - 1;
                        break;
                    }
                }
                if (end < 0) end = lexer.End;
            }

            var bytes = new byte[Math.Max(0, end - start)];
            Buffer.BlockCopy(data, start, bytes, 0, bytes.Length);
            lexer.Position = end;
            // Skip to just after "EI".
            object t;
            while (lexer.TryReadObject(out t))
            {
                var op = t as PdfOperator;
                if (op != null && op.Name == "EI") break;
            }

            _listener.OnImage(dict, bytes, resources, ctm);
        }

        private int InlineComponents(object cs, PdfDictionary resources)
        {
            string name = PdfValue.NameOf(cs);
            if (name == "DeviceRGB" || name == "CalRGB") return 3;
            if (name == "DeviceCMYK") return 4;
            if (name == "DeviceGray" || name == null) return 1;
            if (cs is PdfArray) return 1; // Indexed
            var csRes = _doc.ResolveDict(resources.Get("ColorSpace"));
            var named = csRes == null ? null : _doc.Resolve(csRes.Get(name));
            var arr = named as PdfArray;
            if (arr != null && arr.Count > 0)
            {
                string fam = PdfValue.NameOf(_doc.Resolve(arr[0]));
                if (fam == "Indexed" || fam == "Separation") return 1;
                if (fam == "ICCBased")
                {
                    var s = arr.Count > 1 ? _doc.Resolve(arr[1]) as PdfStream : null;
                    return s == null ? 3 : PdfValue.ToInt(_doc.Resolve(s.Dictionary.Get("N")), 3);
                }
            }
            return 3;
        }

        private static object ExpandInlineName(object value)
        {
            var n = value as PdfName;
            if (n != null)
            {
                string full;
                return InlineNames.TryGetValue(n.Value, out full) ? new PdfName(full) : n;
            }
            var arr = value as PdfArray;
            if (arr != null)
            {
                for (int i = 0; i < arr.Count; i++) arr[i] = ExpandInlineName(arr[i]);
            }
            return value;
        }
    }
}
