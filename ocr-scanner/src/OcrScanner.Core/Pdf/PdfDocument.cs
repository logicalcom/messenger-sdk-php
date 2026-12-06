using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace OcrScanner.Pdf
{
    /// <summary>
    /// Reads the structure of a PDF file: cross-reference tables/streams, indirect objects,
    /// object streams, encryption (standard handler, empty user password) and the page tree.
    /// Damaged files are recovered by scanning for "n g obj" markers.
    /// </summary>
    public sealed class PdfDocument
    {
        private readonly byte[] _data;
        private readonly Dictionary<int, XrefEntry> _xref = new Dictionary<int, XrefEntry>();
        private readonly Dictionary<int, object> _cache = new Dictionary<int, object>();
        private readonly Dictionary<int, List<KeyValuePair<int, int>>> _objStreamIndex = new Dictionary<int, List<KeyValuePair<int, int>>>();
        private readonly HashSet<int> _loading = new HashSet<int>();
        private PdfSecurity _security;

        public PdfDictionary Trailer { get; private set; }
        public List<PdfPage> Pages { get; private set; }

        private struct XrefEntry
        {
            public long Offset;        // byte offset for type 1
            public int ObjStream;      // containing object stream for type 2, else -1
            public int IndexInStream;
        }

        public static PdfDocument Open(string path)
        {
            return new PdfDocument(File.ReadAllBytes(path));
        }

        public PdfDocument(byte[] data)
        {
            _data = data;
            Trailer = new PdfDictionary();
            bool ok;
            try
            {
                ok = ReadXrefChain();
            }
            catch (Exception)
            {
                ok = false;
            }
            if (!ok || !Trailer.ContainsKey("Root"))
            {
                RebuildXref();
            }

            object encrypt = Trailer.Get("Encrypt");
            if (encrypt != null)
            {
                var encDict = Resolve(encrypt) as PdfDictionary;
                if (encDict != null)
                {
                    _security = new PdfSecurity(encDict, Trailer.Get("ID") as PdfArray);
                    // Objects read so far were not decrypted.
                    _cache.Clear();
                    _objStreamIndex.Clear();
                    _objStreamData.Clear();
                    _objStreamFirst.Clear();
                    if (encrypt is PdfRef) _security.EncryptDictObject = ((PdfRef)encrypt).Number;
                }
            }

            Pages = new List<PdfPage>();
            var root = Resolve(Trailer.Get("Root")) as PdfDictionary;
            if (root == null) throw new InvalidDataException("PDF has no document catalog.");
            var pagesRoot = Resolve(root.Get("Pages")) as PdfDictionary;
            if (pagesRoot != null) CollectPages(pagesRoot, new PdfDictionary(), new HashSet<PdfDictionary>());
        }

        // ---------------------------------------------------------------- cross-reference

        private bool ReadXrefChain()
        {
            byte[] startxref = Encoding.ASCII.GetBytes("startxref");
            int p = PdfLexer.LastIndexOf(_data, startxref, _data.Length - 1);
            if (p < 0) return false;
            var lexer = new PdfLexer(_data, p + startxref.Length);
            long offset = (long)PdfValue.ToDouble(lexer.ReadObject(), -1);
            var seen = new HashSet<long>();
            bool first = true;

            while (offset >= 0 && offset < _data.Length && seen.Add(offset))
            {
                PdfDictionary trailer = ReadXrefSection((int)offset);
                if (trailer == null) return false;
                if (first)
                {
                    foreach (var kv in trailer) Trailer[kv.Key] = kv.Value;
                    first = false;
                }
                else
                {
                    foreach (var kv in trailer) if (!Trailer.ContainsKey(kv.Key)) Trailer[kv.Key] = kv.Value;
                }

                // Hybrid files: an extra xref stream referenced from the trailer.
                object xrefStm = trailer.Get("XRefStm");
                if (xrefStm != null)
                {
                    long so = (long)PdfValue.ToDouble(xrefStm, -1);
                    if (so > 0 && so < _data.Length && seen.Add(so)) ReadXrefSection((int)so);
                }

                object prev = trailer.Get("Prev");
                offset = prev == null ? -1 : (long)PdfValue.ToDouble(prev, -1);
            }
            return !first;
        }

        private PdfDictionary ReadXrefSection(int offset)
        {
            var lexer = new PdfLexer(_data, offset);
            lexer.SkipWhitespace();
            if (Matches(lexer.Position, "xref"))
            {
                lexer.Position += 4;
                return ReadXrefTable(lexer);
            }
            return ReadXrefStream(lexer);
        }

        private PdfDictionary ReadXrefTable(PdfLexer lexer)
        {
            while (true)
            {
                lexer.SkipWhitespace();
                if (Matches(lexer.Position, "trailer"))
                {
                    lexer.Position += 7;
                    return lexer.ReadObject() as PdfDictionary;
                }
                int start = PdfValue.ToInt(lexer.ReadObject(), -1);
                int count = PdfValue.ToInt(lexer.ReadObject(), -1);
                if (start < 0 || count < 0) return null;
                for (int i = 0; i < count; i++)
                {
                    lexer.SkipWhitespace();
                    // Each entry: "oooooooooo ggggg n" (20 bytes, but be lenient about spacing).
                    long off = (long)PdfValue.ToDouble(lexer.ReadObject(), 0);
                    lexer.ReadObject(); // generation
                    var type = lexer.ReadObject() as PdfOperator;
                    int num = start + i;
                    if (type != null && type.Name == "n" && !_xref.ContainsKey(num) && off > 0)
                    {
                        _xref[num] = new XrefEntry { Offset = off, ObjStream = -1 };
                    }
                    else if (!_xref.ContainsKey(num) && type != null && type.Name == "f")
                    {
                        _xref[num] = new XrefEntry { Offset = 0, ObjStream = -2 }; // free
                    }
                }
            }
        }

        private PdfDictionary ReadXrefStream(PdfLexer lexer)
        {
            object obj = ReadIndirectAt(lexer.Position, -1);
            var stream = obj as PdfStream;
            if (stream == null) return null;
            var dict = stream.Dictionary;
            byte[] data = PdfFilters.Decode(this, dict, stream.RawData).Data;

            var w = dict.Get("W") as PdfArray;
            if (w == null || w.Count < 3) return null;
            int w0 = PdfValue.ToInt(w[0]), w1 = PdfValue.ToInt(w[1]), w2 = PdfValue.ToInt(w[2]);
            int entrySize = w0 + w1 + w2;
            int size = PdfValue.ToInt(dict.Get("Size"));

            var index = dict.Get("Index") as PdfArray;
            var ranges = new List<int>();
            if (index != null) foreach (var o in index) ranges.Add(PdfValue.ToInt(o));
            else { ranges.Add(0); ranges.Add(size); }

            int pos = 0;
            for (int r = 0; r + 1 < ranges.Count; r += 2)
            {
                int start = ranges[r], count = ranges[r + 1];
                for (int i = 0; i < count && pos + entrySize <= data.Length; i++)
                {
                    long type = w0 == 0 ? 1 : ReadField(data, pos, w0);
                    long f2 = ReadField(data, pos + w0, w1);
                    long f3 = ReadField(data, pos + w0 + w1, w2);
                    pos += entrySize;
                    int num = start + i;
                    if (_xref.ContainsKey(num)) continue;
                    if (type == 1) _xref[num] = new XrefEntry { Offset = f2, ObjStream = -1 };
                    else if (type == 2) _xref[num] = new XrefEntry { ObjStream = (int)f2, IndexInStream = (int)f3 };
                    else if (type == 0) _xref[num] = new XrefEntry { ObjStream = -2 };
                }
            }
            return dict;
        }

        private static long ReadField(byte[] d, int pos, int width)
        {
            long v = 0;
            for (int i = 0; i < width; i++) v = (v << 8) | d[pos + i];
            return v;
        }

        /// <summary>Recovery for damaged files: find every "n g obj" and every trailer.</summary>
        private void RebuildXref()
        {
            _xref.Clear();
            _cache.Clear();
            for (int i = 0; i < _data.Length - 4; i++)
            {
                if (_data[i] != 'o' || _data[i + 1] != 'b' || _data[i + 2] != 'j') continue;
                if (i + 3 < _data.Length && !PdfLexer.IsWhitespace(_data[i + 3]) && !PdfLexer.IsDelimiter(_data[i + 3])) continue;
                // Walk back over "num gen ".
                int p = i - 1;
                while (p >= 0 && PdfLexer.IsWhitespace(_data[p])) p--;
                int genEnd = p;
                while (p >= 0 && _data[p] >= '0' && _data[p] <= '9') p--;
                if (p == genEnd) continue;
                int gen = int.Parse(Encoding.ASCII.GetString(_data, p + 1, genEnd - p));
                while (p >= 0 && PdfLexer.IsWhitespace(_data[p])) p--;
                int numEnd = p;
                while (p >= 0 && _data[p] >= '0' && _data[p] <= '9') p--;
                if (p == numEnd) continue;
                int num;
                if (!int.TryParse(Encoding.ASCII.GetString(_data, p + 1, numEnd - p), out num)) continue;
                _xref[num] = new XrefEntry { Offset = p + 1, ObjStream = -1 }; // later definitions win
                if (gen < 0) continue;
            }

            // Trailer dictionaries (classic files).
            byte[] trailerKw = Encoding.ASCII.GetBytes("trailer");
            int t = 0;
            while ((t = PdfLexer.IndexOf(_data, trailerKw, t, _data.Length)) >= 0)
            {
                var lexer = new PdfLexer(_data, t + trailerKw.Length);
                var dict = lexer.ReadObject() as PdfDictionary;
                if (dict != null) foreach (var kv in dict) Trailer[kv.Key] = kv.Value;
                t += trailerKw.Length;
            }

            // Objects inside object streams, and a catalog if there is still no Root.
            var nums = new List<int>(_xref.Keys);
            foreach (int num in nums)
            {
                object o;
                try { o = GetObject(num); }
                catch (Exception) { continue; }
                var s = o as PdfStream;
                var d = s != null ? s.Dictionary : o as PdfDictionary;
                if (d == null) continue;
                string type = PdfValue.NameOf(d.Get("Type"));
                if (type == "ObjStm" && s != null) IndexObjectStream(num, s, true);
                if (type == "XRef" && s != null)
                {
                    foreach (var kv in s.Dictionary) if (!Trailer.ContainsKey(kv.Key) && kv.Key != "Length" && kv.Key != "Filter") Trailer[kv.Key] = kv.Value;
                }
                if (type == "Catalog" && !Trailer.ContainsKey("Root")) Trailer["Root"] = new PdfRef(num, 0);
            }
            if (!Trailer.ContainsKey("Root"))
            {
                foreach (int num in new List<int>(_xref.Keys))
                {
                    var d = SafeGet(num) as PdfDictionary;
                    if (d != null && PdfValue.NameOf(d.Get("Type")) == "Catalog")
                    {
                        Trailer["Root"] = new PdfRef(num, 0);
                        break;
                    }
                }
            }
        }

        private object SafeGet(int num)
        {
            try { return GetObject(num); }
            catch (Exception) { return null; }
        }

        private bool Matches(int pos, string word)
        {
            if (pos + word.Length > _data.Length) return false;
            for (int i = 0; i < word.Length; i++) if (_data[pos + i] != word[i]) return false;
            return true;
        }

        // ---------------------------------------------------------------- objects

        /// <summary>Follows indirect references until a direct value is reached.</summary>
        public object Resolve(object o)
        {
            int guard = 0;
            while (o is PdfRef && guard++ < 32) o = GetObject(((PdfRef)o).Number);
            return o;
        }

        public PdfDictionary ResolveDict(object o)
        {
            o = Resolve(o);
            var s = o as PdfStream;
            return s != null ? s.Dictionary : o as PdfDictionary;
        }

        public object GetObject(int number)
        {
            object cached;
            if (_cache.TryGetValue(number, out cached)) return cached;

            XrefEntry entry;
            if (!_xref.TryGetValue(number, out entry) || entry.ObjStream == -2) return null;
            if (!_loading.Add(number)) return null; // reference cycle (e.g. a /Length pointing at itself)

            object result = null;
            try
            {
                if (entry.ObjStream >= 0) result = ReadFromObjectStream(number, entry);
                else result = ReadIndirectAt((int)entry.Offset, number);
            }
            catch (Exception)
            {
                result = null;
            }
            finally
            {
                _loading.Remove(number);
            }
            _cache[number] = result;
            return result;
        }

        private object ReadIndirectAt(int offset, int expectedNumber)
        {
            if (offset < 0 || offset >= _data.Length) return null;
            var lexer = new PdfLexer(_data, offset);
            int num = PdfValue.ToInt(lexer.ReadObject(), -1);
            lexer.ParseReferences = false;
            int gen = PdfValue.ToInt(lexer.ReadObject(), 0);
            lexer.ParseReferences = true;
            var kw = lexer.ReadObject() as PdfOperator;
            if (kw == null || kw.Name != "obj") return null;
            if (expectedNumber >= 0 && num != expectedNumber) return null;

            object value = lexer.ReadObject();
            var dict = value as PdfDictionary;
            if (dict != null)
            {
                int save = lexer.Position;
                lexer.SkipWhitespace();
                if (Matches(lexer.Position, "stream"))
                {
                    lexer.Position += 6;
                    if (lexer.Position < _data.Length && _data[lexer.Position] == '\r') lexer.Position++;
                    if (lexer.Position < _data.Length && _data[lexer.Position] == '\n') lexer.Position++;
                    int start = lexer.Position;
                    int length = PdfValue.ToInt(Resolve(dict.Get("Length")), -1);
                    int end = start + length;
                    if (length < 0 || end > _data.Length || !EndstreamFollows(end))
                    {
                        // Wrong or missing /Length: search for the endstream keyword instead.
                        int e = PdfLexer.IndexOf(_data, Encoding.ASCII.GetBytes("endstream"), start, _data.Length);
                        end = e < 0 ? _data.Length : e;
                        while (end > start && (_data[end - 1] == '\n' || _data[end - 1] == '\r')) end--;
                    }
                    var raw = new byte[end - start];
                    Buffer.BlockCopy(_data, start, raw, 0, raw.Length);
                    var stream = new PdfStream(dict, raw) { ObjectNumber = num, Generation = gen };
                    if (_security != null && PdfValue.NameOf(dict.Get("Type")) != "XRef")
                    {
                        _security.DecryptStream(stream);
                    }
                    if (_security != null) _security.DecryptStrings(dict, num, gen);
                    return stream;
                }
                lexer.Position = save;
            }
            if (_security != null && num != _security.EncryptDictObject) value = _security.DecryptStrings(value, num, gen);
            return value;
        }

        private bool EndstreamFollows(int pos)
        {
            var lexer = new PdfLexer(_data, pos);
            lexer.SkipWhitespace();
            return Matches(lexer.Position, "endstream");
        }

        private object ReadFromObjectStream(int number, XrefEntry entry)
        {
            List<KeyValuePair<int, int>> index;
            if (!_objStreamIndex.TryGetValue(entry.ObjStream, out index))
            {
                var stream = GetObject(entry.ObjStream) as PdfStream;
                if (stream == null) return null;
                index = IndexObjectStream(entry.ObjStream, stream, false);
            }
            byte[] data = _objStreamData[entry.ObjStream];
            int first = _objStreamFirst[entry.ObjStream];
            foreach (var kv in index)
            {
                if (kv.Key != number) continue;
                var lexer = new PdfLexer(data, first + kv.Value);
                return lexer.ReadObject(); // objects in object streams are not separately encrypted
            }
            return null;
        }

        private readonly Dictionary<int, byte[]> _objStreamData = new Dictionary<int, byte[]>();
        private readonly Dictionary<int, int> _objStreamFirst = new Dictionary<int, int>();

        private List<KeyValuePair<int, int>> IndexObjectStream(int streamNumber, PdfStream stream, bool registerInXref)
        {
            byte[] data = PdfFilters.Decode(this, stream.Dictionary, stream.RawData).Data;
            int n = PdfValue.ToInt(stream.Dictionary.Get("N"));
            int first = PdfValue.ToInt(stream.Dictionary.Get("First"));
            var lexer = new PdfLexer(data) { ParseReferences = false };
            var list = new List<KeyValuePair<int, int>>();
            for (int i = 0; i < n; i++)
            {
                int num = PdfValue.ToInt(lexer.ReadObject(), -1);
                int off = PdfValue.ToInt(lexer.ReadObject(), -1);
                if (num < 0 || off < 0) break;
                list.Add(new KeyValuePair<int, int>(num, off));
                if (registerInXref && !_xref.ContainsKey(num))
                {
                    _xref[num] = new XrefEntry { ObjStream = streamNumber, IndexInStream = i };
                }
            }
            _objStreamIndex[streamNumber] = list;
            _objStreamData[streamNumber] = data;
            _objStreamFirst[streamNumber] = first;
            return list;
        }

        /// <summary>Decoded bytes of a stream with general filters applied (image codecs left in place).</summary>
        public DecodedStream DecodeStream(PdfStream stream)
        {
            return PdfFilters.Decode(this, stream.Dictionary, stream.RawData);
        }

        // ---------------------------------------------------------------- pages

        private static readonly string[] Inheritable = { "Resources", "MediaBox", "CropBox", "Rotate" };

        private void CollectPages(PdfDictionary node, PdfDictionary inherited, HashSet<PdfDictionary> visited)
        {
            if (!visited.Add(node)) return;
            var inh = new PdfDictionary();
            foreach (var kv in inherited) inh[kv.Key] = kv.Value;
            foreach (string key in Inheritable)
            {
                object v = node.Get(key);
                if (v != null) inh[key] = v;
            }

            var kids = Resolve(node.Get("Kids")) as PdfArray;
            string type = PdfValue.NameOf(node.Get("Type"));
            if (kids == null || type == "Page")
            {
                Pages.Add(new PdfPage(this, node, inh, Pages.Count + 1));
                return;
            }
            foreach (object kid in kids)
            {
                var d = Resolve(kid) as PdfDictionary;
                if (d != null) CollectPages(d, inh, visited);
            }
        }
    }

    /// <summary>One page with inherited attributes resolved.</summary>
    public sealed class PdfPage
    {
        public readonly PdfDocument Document;
        public readonly PdfDictionary Dictionary;
        public readonly int Number;
        public readonly PdfDictionary Resources;
        /// <summary>Visible area in default user space: x0, y0, x1, y1 (points).</summary>
        public readonly double[] Box;
        /// <summary>Clockwise display rotation in degrees (0, 90, 180, 270).</summary>
        public readonly int Rotate;

        internal PdfPage(PdfDocument doc, PdfDictionary dict, PdfDictionary inherited, int number)
        {
            Document = doc;
            Dictionary = dict;
            Number = number;
            Resources = doc.ResolveDict(inherited.Get("Resources")) ?? new PdfDictionary();
            Box = ReadBox(doc, inherited.Get("CropBox")) ?? ReadBox(doc, inherited.Get("MediaBox")) ?? new double[] { 0, 0, 612, 792 };
            int rot = PdfValue.ToInt(doc.Resolve(inherited.Get("Rotate")));
            Rotate = ((rot % 360) + 360) % 360 / 90 * 90;
        }

        private static double[] ReadBox(PdfDocument doc, object o)
        {
            var arr = doc.Resolve(o) as PdfArray;
            if (arr == null || arr.Count < 4) return null;
            double x0 = PdfValue.ToDouble(doc.Resolve(arr[0])), y0 = PdfValue.ToDouble(doc.Resolve(arr[1]));
            double x1 = PdfValue.ToDouble(doc.Resolve(arr[2])), y1 = PdfValue.ToDouble(doc.Resolve(arr[3]));
            if (x1 - x0 == 0 || y1 - y0 == 0) return null;
            return new[] { Math.Min(x0, x1), Math.Min(y0, y1), Math.Max(x0, x1), Math.Max(y0, y1) };
        }

        public double WidthPoints { get { return Box[2] - Box[0]; } }
        public double HeightPoints { get { return Box[3] - Box[1]; } }

        /// <summary>Concatenated, decoded content stream(s) of the page.</summary>
        public byte[] GetContent()
        {
            object c = Document.Resolve(Dictionary.Get("Contents"));
            var parts = new List<byte[]>();
            if (c is PdfStream) parts.Add(Document.DecodeStream((PdfStream)c).Data);
            else if (c is PdfArray)
            {
                foreach (object o in (PdfArray)c)
                {
                    var s = Document.Resolve(o) as PdfStream;
                    if (s != null) parts.Add(Document.DecodeStream(s).Data);
                }
            }
            var ms = new MemoryStream();
            foreach (var p in parts)
            {
                ms.Write(p, 0, p.Length);
                ms.WriteByte((byte)'\n');
            }
            return ms.ToArray();
        }
    }
}
