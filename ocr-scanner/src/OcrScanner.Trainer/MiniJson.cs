using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace OcrScanner.Trainer
{
    /// <summary>Tiny JSON reader: objects become Dictionary&lt;string, object&gt;, arrays List&lt;object&gt;, numbers double.</summary>
    internal sealed class MiniJson
    {
        private readonly string _s;
        private int _i;

        private MiniJson(string s) { _s = s; }

        public static object Parse(string text)
        {
            var p = new MiniJson(text);
            object v = p.Value();
            p.Ws();
            if (p._i != p._s.Length) throw new FormatException("Extra text after JSON value.");
            return v;
        }

        private void Ws()
        {
            while (_i < _s.Length && char.IsWhiteSpace(_s[_i])) _i++;
        }

        private object Value()
        {
            Ws();
            if (_i >= _s.Length) throw new FormatException("Unexpected end of JSON.");
            char c = _s[_i];
            if (c == '{') return Obj();
            if (c == '[') return Arr();
            if (c == '"') return Str();
            if (c == 't' && Take("true")) return true;
            if (c == 'f' && Take("false")) return false;
            if (c == 'n' && Take("null")) return null;
            return Num();
        }

        private bool Take(string word)
        {
            if (string.CompareOrdinal(_s, _i, word, 0, word.Length) != 0) throw new FormatException("Bad JSON literal.");
            _i += word.Length;
            return true;
        }

        private Dictionary<string, object> Obj()
        {
            var d = new Dictionary<string, object>();
            _i++;
            Ws();
            if (_s[_i] == '}') { _i++; return d; }
            while (true)
            {
                Ws();
                string key = Str();
                Ws();
                if (_s[_i++] != ':') throw new FormatException("Expected ':' in JSON.");
                d[key] = Value();
                Ws();
                char c = _s[_i++];
                if (c == '}') return d;
                if (c != ',') throw new FormatException("Expected ',' in JSON object.");
            }
        }

        private List<object> Arr()
        {
            var a = new List<object>();
            _i++;
            Ws();
            if (_s[_i] == ']') { _i++; return a; }
            while (true)
            {
                a.Add(Value());
                Ws();
                char c = _s[_i++];
                if (c == ']') return a;
                if (c != ',') throw new FormatException("Expected ',' in JSON array.");
            }
        }

        private string Str()
        {
            if (_s[_i] != '"') throw new FormatException("Expected string in JSON.");
            _i++;
            var sb = new StringBuilder();
            while (true)
            {
                char c = _s[_i++];
                if (c == '"') return sb.ToString();
                if (c != '\\') { sb.Append(c); continue; }
                char e = _s[_i++];
                switch (e)
                {
                    case 'n': sb.Append('\n'); break;
                    case 't': sb.Append('\t'); break;
                    case 'r': sb.Append('\r'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case 'u':
                        sb.Append((char)int.Parse(_s.Substring(_i, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture));
                        _i += 4;
                        break;
                    default: sb.Append(e); break;
                }
            }
        }

        private double Num()
        {
            int start = _i;
            while (_i < _s.Length && "+-0123456789.eE".IndexOf(_s[_i]) >= 0) _i++;
            return double.Parse(_s.Substring(start, _i - start), NumberStyles.Float, CultureInfo.InvariantCulture);
        }
    }
}
