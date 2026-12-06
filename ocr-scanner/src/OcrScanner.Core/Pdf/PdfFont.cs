using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace OcrScanner.Pdf
{
    /// <summary>One character code read from a text-showing string.</summary>
    public struct PdfGlyphCode
    {
        public int Code;
        public int ByteLength;
        /// <summary>Unicode text, or null when the font gives no way to know.</summary>
        public string Text;
        /// <summary>Advance width in glyph space (1/1000 of the font size).</summary>
        public double Width;
    }

    /// <summary>
    /// Maps the bytes of PDF text strings to Unicode and glyph widths, for simple fonts
    /// (Type1, TrueType, Type3) and composite (Type0/CID) fonts.
    /// </summary>
    public sealed class PdfFont
    {
        private readonly bool _composite;
        private readonly CMap _toUnicode;
        private readonly CMap _encodingCMap;     // Type0 code -> CID (null = Identity)
        private readonly string[] _simpleEncoding = new string[256];
        private readonly Dictionary<int, double> _widths = new Dictionary<int, double>();
        private readonly double _defaultWidth;
        private readonly double _widthScale = 1.0; // Type3: FontMatrix scale relative to 1/1000

        public PdfFont(PdfDocument doc, PdfDictionary dict)
        {
            string subtype = PdfValue.NameOf(dict.Get("Subtype"));
            _composite = subtype == "Type0";

            var toUni = doc.Resolve(dict.Get("ToUnicode")) as PdfStream;
            if (toUni != null)
            {
                try { _toUnicode = CMap.Parse(doc.DecodeStream(toUni).Data); }
                catch (Exception) { _toUnicode = null; }
            }

            if (_composite)
            {
                object enc = doc.Resolve(dict.Get("Encoding"));
                var encStream = enc as PdfStream;
                if (encStream != null)
                {
                    try { _encodingCMap = CMap.Parse(doc.DecodeStream(encStream).Data); }
                    catch (Exception) { _encodingCMap = null; }
                }
                var descendants = doc.Resolve(dict.Get("DescendantFonts")) as PdfArray;
                var cid = descendants != null && descendants.Count > 0 ? doc.ResolveDict(descendants[0]) : null;
                _defaultWidth = cid == null ? 1000 : PdfValue.ToDouble(doc.Resolve(cid.Get("DW")), 1000);
                if (cid != null) ReadCidWidths(doc, doc.Resolve(cid.Get("W")) as PdfArray);
            }
            else
            {
                ReadSimpleEncoding(doc, dict, subtype);
                int first = PdfValue.ToInt(doc.Resolve(dict.Get("FirstChar")));
                var widths = doc.Resolve(dict.Get("Widths")) as PdfArray;
                if (widths != null)
                {
                    for (int i = 0; i < widths.Count; i++) _widths[first + i] = PdfValue.ToDouble(doc.Resolve(widths[i]));
                }
                var descriptor = doc.ResolveDict(dict.Get("FontDescriptor"));
                double missing = descriptor == null ? 0 : PdfValue.ToDouble(doc.Resolve(descriptor.Get("MissingWidth")));
                string baseFont = PdfValue.NameOf(dict.Get("BaseFont")) ?? "";
                _defaultWidth = missing > 0 ? missing : baseFont.IndexOf("Courier", StringComparison.OrdinalIgnoreCase) >= 0 ? 600 : 500;

                if (subtype == "Type3")
                {
                    var fm = doc.Resolve(dict.Get("FontMatrix")) as PdfArray;
                    if (fm != null && fm.Count > 0) _widthScale = PdfValue.ToDouble(doc.Resolve(fm[0]), 0.001) * 1000;
                }
            }
        }

        public bool IsComposite { get { return _composite; } }

        /// <summary>Splits a string into character codes and maps each to Unicode and width.</summary>
        public List<PdfGlyphCode> Decode(byte[] bytes)
        {
            var result = new List<PdfGlyphCode>(bytes.Length);
            int i = 0;
            while (i < bytes.Length)
            {
                int len = 1;
                if (_composite)
                {
                    len = _encodingCMap != null ? _encodingCMap.CodeLength(bytes, i) : 2;
                }
                else if (_toUnicode != null && _toUnicode.HasMultiByteCodespace)
                {
                    len = _toUnicode.CodeLength(bytes, i);
                }
                len = Math.Max(1, Math.Min(len, bytes.Length - i));
                int code = 0;
                for (int k = 0; k < len; k++) code = (code << 8) | bytes[i + k];
                i += len;

                string text = null;
                if (_toUnicode != null) text = _toUnicode.LookupUnicode(code, len);
                if (text == null && !_composite) text = _simpleEncoding[code & 0xFF];

                int widthKey = code;
                if (_composite && _encodingCMap != null)
                {
                    int cid;
                    if (_encodingCMap.TryLookupCid(code, len, out cid)) widthKey = cid;
                }
                double w;
                if (!_widths.TryGetValue(widthKey, out w)) w = _defaultWidth;

                result.Add(new PdfGlyphCode { Code = code, ByteLength = len, Text = text, Width = w * _widthScale });
            }
            return result;
        }

        private void ReadCidWidths(PdfDocument doc, PdfArray w)
        {
            if (w == null) return;
            int i = 0;
            while (i < w.Count)
            {
                int first = PdfValue.ToInt(doc.Resolve(w[i]));
                if (i + 1 >= w.Count) break;
                var list = doc.Resolve(w[i + 1]) as PdfArray;
                if (list != null)
                {
                    for (int k = 0; k < list.Count; k++) _widths[first + k] = PdfValue.ToDouble(doc.Resolve(list[k]));
                    i += 2;
                }
                else
                {
                    if (i + 2 >= w.Count) break;
                    int last = PdfValue.ToInt(doc.Resolve(w[i + 1]));
                    double width = PdfValue.ToDouble(doc.Resolve(w[i + 2]));
                    for (int c = first; c <= last && c - first < 65536; c++) _widths[c] = width;
                    i += 3;
                }
            }
        }

        private void ReadSimpleEncoding(PdfDocument doc, PdfDictionary dict, string subtype)
        {
            object enc = doc.Resolve(dict.Get("Encoding"));
            string baseName = PdfValue.NameOf(enc);
            PdfArray differences = null;
            var encDict = enc as PdfDictionary;
            if (encDict != null)
            {
                baseName = PdfValue.NameOf(encDict.Get("BaseEncoding"));
                differences = doc.Resolve(encDict.Get("Differences")) as PdfArray;
            }
            if (baseName == null)
            {
                string baseFont = PdfValue.NameOf(dict.Get("BaseFont")) ?? "";
                if (baseFont.Contains("Symbol") || baseFont.Contains("Dingbats")) baseName = "None";
                else baseName = subtype == "TrueType" ? "WinAnsiEncoding" : "StandardEncoding";
            }
            Encodings.Fill(baseName, _simpleEncoding);

            if (differences != null)
            {
                int code = 0;
                foreach (object o in differences)
                {
                    object v = doc.Resolve(o);
                    if (v is double) code = (int)(double)v;
                    else if (v is PdfName)
                    {
                        if (code >= 0 && code < 256) _simpleEncoding[code] = GlyphNames.ToUnicode(((PdfName)v).Value);
                        code++;
                    }
                }
            }
        }
    }

    /// <summary>Parser for CMap files (ToUnicode maps and CID encoding maps).</summary>
    public sealed class CMap
    {
        private readonly List<int[]> _codespaces = new List<int[]>(); // {length, low, high}
        private readonly Dictionary<long, string> _unicode = new Dictionary<long, string>();
        private readonly List<UnicodeRange> _unicodeRanges = new List<UnicodeRange>();
        private readonly Dictionary<long, int> _cids = new Dictionary<long, int>();
        private readonly List<int[]> _cidRanges = new List<int[]>(); // {length, low, high, cid}

        private struct UnicodeRange
        {
            public int Length, Low, High;
            public byte[] Start;
        }

        public bool HasMultiByteCodespace
        {
            get
            {
                foreach (var c in _codespaces) if (c[0] > 1) return true;
                return false;
            }
        }

        public static CMap Parse(byte[] data)
        {
            var map = new CMap();
            var tokens = PdfLexer.ReadAll(data);
            for (int i = 0; i < tokens.Count; i++)
            {
                var op = tokens[i] as PdfOperator;
                if (op == null) continue;
                switch (op.Name)
                {
                    case "begincodespacerange":
                        for (i++; i + 1 < tokens.Count && !(tokens[i] is PdfOperator); i += 2)
                        {
                            var lo = tokens[i] as PdfString;
                            var hi = tokens[i + 1] as PdfString;
                            if (lo != null && hi != null) map._codespaces.Add(new[] { lo.Bytes.Length, ToInt(lo.Bytes), ToInt(hi.Bytes) });
                        }
                        i--;
                        break;
                    case "beginbfchar":
                        for (i++; i + 1 < tokens.Count && !(tokens[i] is PdfOperator); i += 2)
                        {
                            var src = tokens[i] as PdfString;
                            if (src == null) continue;
                            string dst = DestinationText(tokens[i + 1]);
                            if (dst != null) map._unicode[Key(ToInt(src.Bytes), src.Bytes.Length)] = dst;
                        }
                        i--;
                        break;
                    case "beginbfrange":
                        for (i++; i + 2 < tokens.Count && !(tokens[i] is PdfOperator); i += 3)
                        {
                            var lo = tokens[i] as PdfString;
                            var hi = tokens[i + 1] as PdfString;
                            if (lo == null || hi == null) continue;
                            int low = ToInt(lo.Bytes), high = ToInt(hi.Bytes), len = lo.Bytes.Length;
                            var arr = tokens[i + 2] as PdfArray;
                            if (arr != null)
                            {
                                for (int k = 0; k < arr.Count && low + k <= high; k++)
                                {
                                    string t = DestinationText(arr[k]);
                                    if (t != null) map._unicode[Key(low + k, len)] = t;
                                }
                            }
                            else
                            {
                                var start = tokens[i + 2] as PdfString;
                                if (start != null && high >= low)
                                {
                                    map._unicodeRanges.Add(new UnicodeRange { Length = len, Low = low, High = high, Start = start.Bytes });
                                }
                            }
                        }
                        i--;
                        break;
                    case "begincidchar":
                        for (i++; i + 1 < tokens.Count && !(tokens[i] is PdfOperator); i += 2)
                        {
                            var src = tokens[i] as PdfString;
                            if (src != null) map._cids[Key(ToInt(src.Bytes), src.Bytes.Length)] = PdfValue.ToInt(tokens[i + 1]);
                        }
                        i--;
                        break;
                    case "begincidrange":
                        for (i++; i + 2 < tokens.Count && !(tokens[i] is PdfOperator); i += 3)
                        {
                            var lo = tokens[i] as PdfString;
                            var hi = tokens[i + 1] as PdfString;
                            if (lo != null && hi != null)
                            {
                                map._cidRanges.Add(new[] { lo.Bytes.Length, ToInt(lo.Bytes), ToInt(hi.Bytes), PdfValue.ToInt(tokens[i + 2]) });
                            }
                        }
                        i--;
                        break;
                }
            }
            return map;
        }

        private static long Key(int code, int length)
        {
            return ((long)length << 32) | (uint)code;
        }

        private static int ToInt(byte[] b)
        {
            int v = 0;
            for (int i = 0; i < b.Length && i < 4; i++) v = (v << 8) | b[i];
            return v;
        }

        private static string DestinationText(object o)
        {
            var s = o as PdfString;
            if (s != null)
            {
                if (s.Bytes.Length == 1) return ((char)s.Bytes[0]).ToString();
                return Encoding.BigEndianUnicode.GetString(s.Bytes);
            }
            var n = o as PdfName;
            return n != null ? GlyphNames.ToUnicode(n.Value) : null;
        }

        /// <summary>How many bytes the code starting at <paramref name="pos"/> uses, from the codespace ranges.</summary>
        public int CodeLength(byte[] bytes, int pos)
        {
            if (_codespaces.Count == 0) return 2;
            for (int len = 1; len <= 4 && pos + len <= bytes.Length; len++)
            {
                int code = 0;
                for (int k = 0; k < len; k++) code = (code << 8) | bytes[pos + k];
                foreach (var cs in _codespaces)
                {
                    if (cs[0] == len && code >= cs[1] && code <= cs[2]) return len;
                }
            }
            // Not in any range: use the shortest codespace length.
            int min = 4;
            foreach (var cs in _codespaces) min = Math.Min(min, cs[0]);
            return min;
        }

        public string LookupUnicode(int code, int length)
        {
            string s;
            if (_unicode.TryGetValue(Key(code, length), out s)) return s;
            foreach (var r in _unicodeRanges)
            {
                if (r.Length != length || code < r.Low || code > r.High) continue;
                // Increment the last byte of the destination by the offset into the range.
                var dst = (byte[])r.Start.Clone();
                int offset = code - r.Low;
                int last = dst.Length - 1;
                int value = dst[last] + offset;
                dst[last] = (byte)(value & 0xFF);
                if (last > 0) dst[last - 1] = (byte)(dst[last - 1] + (value >> 8));
                if (dst.Length == 1) return ((char)dst[0]).ToString();
                return Encoding.BigEndianUnicode.GetString(dst);
            }
            // Some producers write ToUnicode maps with 2-byte destination ranges but 1-byte codes; try loosely.
            if (_unicode.TryGetValue(Key(code, length == 1 ? 2 : 1), out s)) return s;
            return null;
        }

        public bool TryLookupCid(int code, int length, out int cid)
        {
            if (_cids.TryGetValue(Key(code, length), out cid)) return true;
            foreach (var r in _cidRanges)
            {
                if (r[0] == length && code >= r[1] && code <= r[2])
                {
                    cid = r[3] + code - r[1];
                    return true;
                }
            }
            cid = code;
            return false;
        }
    }

    /// <summary>Built-in single-byte encodings.</summary>
    internal static class Encodings
    {
        public static void Fill(string name, string[] table)
        {
            for (int i = 0; i < 256; i++) table[i] = null;
            switch (name)
            {
                case "WinAnsiEncoding":
                    FillFromCodePage(1252, table);
                    break;
                case "MacRomanEncoding":
                    if (!FillFromCodePage(10000, table)) FillFromCodePage(1252, table);
                    break;
                case "None":
                    for (int i = 32; i < 127; i++) table[i] = ((char)i).ToString(); // best effort
                    break;
                default: // StandardEncoding and anything unknown
                    for (int i = 32; i < 127; i++) table[i] = ((char)i).ToString();
                    table[0x27] = "\u2019";
                    table[0x60] = "\u2018";
                    table[0xA1] = "\u00A1"; table[0xA2] = "\u00A2"; table[0xA3] = "\u00A3";
                    table[0xA7] = "\u00A7"; table[0xA9] = "'"; table[0xAA] = "\u201C";
                    table[0xAE] = "\uFB01"; table[0xAF] = "\uFB02"; table[0xB1] = "\u2013";
                    table[0xB7] = "\u2022"; table[0xBA] = "\u201D"; table[0xBC] = "\u2026";
                    table[0xD0] = "\u2014"; table[0xE1] = "\u00C6"; table[0xF1] = "\u00E6";
                    table[0xF5] = "\u0131"; table[0xF8] = "\u0142"; table[0xF9] = "\u00F8"; table[0xFB] = "\u00DF";
                    break;
            }
            table[32] = " ";
        }

        private static bool FillFromCodePage(int codePage, string[] table)
        {
            Encoding enc;
            try { enc = Encoding.GetEncoding(codePage); }
            catch (Exception) { return false; }
            for (int i = 32; i < 256; i++)
            {
                if (i == 127) continue;
                string s = enc.GetString(new[] { (byte)i });
                if (s.Length > 0 && s[0] != '\uFFFD') table[i] = s;
            }
            return true;
        }
    }

    /// <summary>Glyph name to Unicode, covering the names that occur in practice.</summary>
    internal static class GlyphNames
    {
        private static readonly Dictionary<string, string> Map = Build();

        private static Dictionary<string, string> Build()
        {
            var d = new Dictionary<string, string>(StringComparer.Ordinal);
            string[] digits = { "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine" };
            for (int i = 0; i < 10; i++) d[digits[i]] = ((char)('0' + i)).ToString();
            string pairs =
                "space: |exclam:!|quotedbl:\"|numbersign:#|dollar:$|percent:%|ampersand:&|quotesingle:'|quoteright:\u2019|" +
                "parenleft:(|parenright:)|asterisk:*|plus:+|comma:,|hyphen:-|period:.|slash:/|colon::|semicolon:;|" +
                "less:<|equal:=|greater:>|question:?|at:@|bracketleft:[|backslash:\\|bracketright:]|asciicircum:^|" +
                "underscore:_|grave:`|quoteleft:\u2018|braceleft:{|braceright:}|asciitilde:~|" +
                "quotedblleft:\u201C|quotedblright:\u201D|quotesinglbase:\u201A|quotedblbase:\u201E|endash:\u2013|emdash:\u2014|" +
                "bullet:\u2022|ellipsis:\u2026|dagger:\u2020|daggerdbl:\u2021|periodcentered:\u00B7|minus:\u2212|" +
                "fi:fi|fl:fl|ff:ff|ffi:ffi|ffl:ffl|germandbls:\u00DF|AE:\u00C6|ae:\u00E6|OE:\u0152|oe:\u0153|Oslash:\u00D8|oslash:\u00F8|" +
                "Lslash:\u0141|lslash:\u0142|dotlessi:\u0131|copyright:\u00A9|registered:\u00AE|trademark:\u2122|degree:\u00B0|" +
                "section:\u00A7|paragraph:\u00B6|sterling:\u00A3|yen:\u00A5|Euro:\u20AC|euro:\u20AC|cent:\u00A2|currency:\u00A4|" +
                "guillemotleft:\u00AB|guillemotright:\u00BB|guilsinglleft:\u2039|guilsinglright:\u203A|exclamdown:\u00A1|" +
                "questiondown:\u00BF|multiply:\u00D7|divide:\u00F7|plusminus:\u00B1|onehalf:\u00BD|onequarter:\u00BC|" +
                "threequarters:\u00BE|mu:\u00B5|ordfeminine:\u00AA|ordmasculine:\u00BA|nbspace:\u00A0|sfthyphen:\u00AD|" +
                "Eth:\u00D0|eth:\u00F0|Thorn:\u00DE|thorn:\u00FE|brokenbar:\u00A6|logicalnot:\u00AC|macron:\u00AF|" +
                "acute:\u00B4|dieresis:\u00A8|cedilla:\u00B8|circumflex:\u02C6|tilde:\u02DC|perthousand:\u2030|florin:\u0192|" +
                "onesuperior:\u00B9|twosuperior:\u00B2|threesuperior:\u00B3|fraction:\u2044";
            foreach (string pair in pairs.Split('|'))
            {
                int colon = pair.IndexOf(':');
                d[pair.Substring(0, colon)] = pair.Substring(colon + 1);
            }
            d["bar"] = "|"; // not in the list above because '|' is its separator
            return d;
        }

        private static readonly string[][] Accents =
        {
            new[] { "acute", "\u0301" }, new[] { "grave", "\u0300" }, new[] { "circumflex", "\u0302" },
            new[] { "dieresis", "\u0308" }, new[] { "tilde", "\u0303" }, new[] { "ring", "\u030A" },
            new[] { "cedilla", "\u0327" }, new[] { "caron", "\u030C" }, new[] { "ogonek", "\u0328" },
            new[] { "dotaccent", "\u0307" }, new[] { "macron", "\u0304" }, new[] { "breve", "\u0306" },
            new[] { "hungarumlaut", "\u030B" }
        };

        public static string ToUnicode(string name)
        {
            if (string.IsNullOrEmpty(name)) return null;
            string s;
            if (Map.TryGetValue(name, out s)) return s;

            // Suffixes such as "a.sc" or "one.oldstyle".
            int dot = name.IndexOf('.');
            if (dot > 0) return ToUnicode(name.Substring(0, dot));

            // Ligatures written as "f_f_i".
            if (name.IndexOf('_') > 0)
            {
                var sb = new StringBuilder();
                foreach (string part in name.Split('_'))
                {
                    string p = ToUnicode(part);
                    if (p == null) return null;
                    sb.Append(p);
                }
                return sb.ToString();
            }

            if (name.Length == 1 && char.IsLetter(name[0])) return name;

            // uniXXXX[XXXX...] and uXXXX[XX].
            if (name.StartsWith("uni", StringComparison.Ordinal) && name.Length >= 7 && (name.Length - 3) % 4 == 0)
            {
                var sb = new StringBuilder();
                for (int i = 3; i + 4 <= name.Length; i += 4)
                {
                    int cp;
                    if (!int.TryParse(name.Substring(i, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out cp)) return null;
                    sb.Append((char)cp);
                }
                return sb.ToString();
            }
            if (name.Length >= 5 && name.Length <= 7 && name[0] == 'u')
            {
                int cp;
                if (int.TryParse(name.Substring(1), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out cp) && cp <= 0x10FFFF)
                {
                    return char.ConvertFromUtf32(cp);
                }
            }

            // Accented letters: "eacute" -> e + combining acute, then composed.
            foreach (var accent in Accents)
            {
                if (name.Length == accent[0].Length + 1 && name.EndsWith(accent[0], StringComparison.Ordinal) && char.IsLetter(name[0]))
                {
                    return (name[0] + accent[1]).Normalize(NormalizationForm.FormC);
                }
            }
            return null;
        }
    }
}
