using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;

namespace OcrScanner.Pdf
{
    /// <summary>
    /// Tokeniser and object parser for PDF syntax, used for both the file structure and page
    /// content streams.
    /// </summary>
    public sealed class PdfLexer
    {
        private readonly byte[] _data;
        private readonly int _end;
        public int Position;

        /// <summary>When true, "n g R" sequences become <see cref="PdfRef"/> (file objects, not content streams).</summary>
        public bool ParseReferences = true;

        private static readonly object ArrayEnd = new object();
        private static readonly object DictEnd = new object();

        public PdfLexer(byte[] data, int start = 0, int end = -1)
        {
            _data = data;
            Position = start;
            _end = end < 0 ? data.Length : end;
        }

        public bool AtEnd
        {
            get
            {
                SkipWhitespace();
                return Position >= _end;
            }
        }

        public static bool IsWhitespace(byte b)
        {
            return b == 0 || b == 9 || b == 10 || b == 12 || b == 13 || b == 32;
        }

        public static bool IsDelimiter(byte b)
        {
            return b == '(' || b == ')' || b == '<' || b == '>' || b == '[' || b == ']' || b == '{' || b == '}' || b == '/' || b == '%';
        }

        public void SkipWhitespace()
        {
            while (Position < _end)
            {
                byte b = _data[Position];
                if (IsWhitespace(b))
                {
                    Position++;
                }
                else if (b == '%')
                {
                    while (Position < _end && _data[Position] != 10 && _data[Position] != 13) Position++;
                }
                else
                {
                    break;
                }
            }
        }

        /// <summary>Reads one complete object (array and dictionary contents included). Returns null at end of data.</summary>
        public object ReadObject()
        {
            object token = ReadToken();
            return token == ArrayEnd || token == DictEnd ? null : token;
        }

        /// <summary>Reads the next object; returns false at end of input.</summary>
        public bool TryReadObject(out object value)
        {
            SkipWhitespace();
            if (Position >= _end)
            {
                value = null;
                return false;
            }
            value = ReadToken();
            if (value == ArrayEnd || value == DictEnd) value = new PdfOperator(value == ArrayEnd ? "]" : ">>");
            return true;
        }

        private object ReadToken()
        {
            SkipWhitespace();
            if (Position >= _end) return null;
            byte b = _data[Position];

            switch (b)
            {
                case (byte)'/':
                    return ReadName();
                case (byte)'(':
                    return ReadLiteralString();
                case (byte)'[':
                    Position++;
                    return ReadArray();
                case (byte)']':
                    Position++;
                    return ArrayEnd;
                case (byte)'<':
                    if (Position + 1 < _end && _data[Position + 1] == '<')
                    {
                        Position += 2;
                        return ReadDictionary();
                    }
                    return ReadHexString();
                case (byte)'>':
                    Position++;
                    if (Position < _end && _data[Position] == '>') Position++;
                    return DictEnd;
                case (byte)'{':
                case (byte)'}':
                    Position++;
                    return new PdfOperator(((char)b).ToString());
            }

            if ((b >= '0' && b <= '9') || b == '-' || b == '+' || b == '.')
            {
                return ReadNumberOrReference();
            }

            // Keyword / operator.
            int start = Position;
            while (Position < _end && !IsWhitespace(_data[Position]) && !IsDelimiter(_data[Position])) Position++;
            if (Position == start)
            {
                Position++; // stray delimiter; skip it
                return ReadToken();
            }
            string word = Encoding.ASCII.GetString(_data, start, Position - start);
            switch (word)
            {
                case "true": return true;
                case "false": return false;
                case "null": return null;
                default: return new PdfOperator(word);
            }
        }

        private object ReadNumberOrReference()
        {
            double first = ReadNumber();
            if (!ParseReferences || first != Math.Floor(first) || first < 0) return first;

            // Look ahead for "gen R".
            int save = Position;
            SkipWhitespace();
            if (Position < _end && _data[Position] >= '0' && _data[Position] <= '9')
            {
                double gen = ReadNumber();
                SkipWhitespace();
                if (Position < _end && _data[Position] == 'R' &&
                    (Position + 1 >= _end || IsWhitespace(_data[Position + 1]) || IsDelimiter(_data[Position + 1])))
                {
                    Position++;
                    return new PdfRef((int)first, (int)gen);
                }
            }
            Position = save;
            return first;
        }

        private double ReadNumber()
        {
            int start = Position;
            if (_data[Position] == '+' || _data[Position] == '-') Position++;
            while (Position < _end)
            {
                byte c = _data[Position];
                if ((c >= '0' && c <= '9') || c == '.') Position++;
                else if (c == '-' && Position > start) Position++; // tolerate "--5" style garbage
                else break;
            }
            string s = Encoding.ASCII.GetString(_data, start, Position - start);
            double v;
            if (s.StartsWith("--", StringComparison.Ordinal)) s = s.Substring(1);
            return double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out v) ? v : 0;
        }

        private PdfName ReadName()
        {
            Position++; // '/'
            var sb = new StringBuilder();
            while (Position < _end && !IsWhitespace(_data[Position]) && !IsDelimiter(_data[Position]))
            {
                byte c = _data[Position++];
                if (c == '#' && Position + 1 < _end && IsHex(_data[Position]) && IsHex(_data[Position + 1]))
                {
                    c = (byte)(HexValue(_data[Position]) * 16 + HexValue(_data[Position + 1]));
                    Position += 2;
                }
                sb.Append((char)c);
            }
            return new PdfName(sb.ToString());
        }

        private PdfString ReadLiteralString()
        {
            Position++; // '('
            var ms = new MemoryStream();
            int depth = 1;
            while (Position < _end)
            {
                byte c = _data[Position++];
                if (c == '(')
                {
                    depth++;
                    ms.WriteByte(c);
                }
                else if (c == ')')
                {
                    if (--depth == 0) break;
                    ms.WriteByte(c);
                }
                else if (c == '\\' && Position < _end)
                {
                    byte e = _data[Position++];
                    switch (e)
                    {
                        case (byte)'n': ms.WriteByte(10); break;
                        case (byte)'r': ms.WriteByte(13); break;
                        case (byte)'t': ms.WriteByte(9); break;
                        case (byte)'b': ms.WriteByte(8); break;
                        case (byte)'f': ms.WriteByte(12); break;
                        case 13:
                            if (Position < _end && _data[Position] == 10) Position++;
                            break; // line continuation
                        case 10:
                            break;
                        default:
                            if (e >= '0' && e <= '7')
                            {
                                int v = e - '0';
                                for (int i = 0; i < 2 && Position < _end && _data[Position] >= '0' && _data[Position] <= '7'; i++)
                                {
                                    v = v * 8 + (_data[Position++] - '0');
                                }
                                ms.WriteByte((byte)v);
                            }
                            else
                            {
                                ms.WriteByte(e); // \( \) \\ and unknown escapes
                            }
                            break;
                    }
                }
                else
                {
                    ms.WriteByte(c);
                }
            }
            return new PdfString(ms.ToArray());
        }

        private PdfString ReadHexString()
        {
            Position++; // '<'
            var ms = new MemoryStream();
            int hi = -1;
            while (Position < _end)
            {
                byte c = _data[Position++];
                if (c == '>') break;
                if (!IsHex(c)) continue;
                if (hi < 0) hi = HexValue(c);
                else
                {
                    ms.WriteByte((byte)(hi * 16 + HexValue(c)));
                    hi = -1;
                }
            }
            if (hi >= 0) ms.WriteByte((byte)(hi * 16));
            return new PdfString(ms.ToArray());
        }

        private PdfArray ReadArray()
        {
            var arr = new PdfArray();
            while (true)
            {
                SkipWhitespace();
                if (Position >= _end) break;
                object o = ReadToken();
                if (o == ArrayEnd) break;
                if (o == DictEnd) continue;
                arr.Add(o);
            }
            return arr;
        }

        private PdfDictionary ReadDictionary()
        {
            var dict = new PdfDictionary();
            while (true)
            {
                SkipWhitespace();
                if (Position >= _end) break;
                object key = ReadToken();
                if (key == DictEnd) break;
                var name = key as PdfName;
                if (name == null)
                {
                    if (key == ArrayEnd) continue;
                    // Malformed: a keyword such as "stream"/"endobj" inside a dictionary means it was not closed.
                    var op = key as PdfOperator;
                    if (op != null && (op.Name == "endobj" || op.Name == "stream" || op.Name == "obj")) break;
                    continue;
                }
                SkipWhitespace();
                object value = ReadToken();
                if (value == DictEnd)
                {
                    dict[name.Value] = null;
                    break;
                }
                if (value == ArrayEnd) value = null;
                dict[name.Value] = value;
            }
            return dict;
        }

        public static bool IsHex(byte c)
        {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        }

        public static int HexValue(byte c)
        {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return c - 'A' + 10;
        }

        /// <summary>Reads raw bytes (used for stream bodies and inline image data).</summary>
        public byte[] ReadBytes(int count)
        {
            count = Math.Max(0, Math.Min(count, _end - Position));
            var r = new byte[count];
            Buffer.BlockCopy(_data, Position, r, 0, count);
            Position += count;
            return r;
        }

        public byte[] Data { get { return _data; } }
        public int End { get { return _end; } }

        /// <summary>Index of a byte sequence at or after <paramref name="from"/>, or -1.</summary>
        public static int IndexOf(byte[] data, byte[] pattern, int from, int end)
        {
            end = Math.Min(end, data.Length) - pattern.Length;
            for (int i = Math.Max(0, from); i <= end; i++)
            {
                int j = 0;
                while (j < pattern.Length && data[i + j] == pattern[j]) j++;
                if (j == pattern.Length) return i;
            }
            return -1;
        }

        public static int LastIndexOf(byte[] data, byte[] pattern, int from)
        {
            for (int i = Math.Min(from, data.Length - pattern.Length); i >= 0; i--)
            {
                int j = 0;
                while (j < pattern.Length && data[i + j] == pattern[j]) j++;
                if (j == pattern.Length) return i;
            }
            return -1;
        }

        public static List<object> ReadAll(byte[] data)
        {
            var lexer = new PdfLexer(data) { ParseReferences = false };
            var list = new List<object>();
            object o;
            while (lexer.TryReadObject(out o)) list.Add(o);
            return list;
        }
    }
}
