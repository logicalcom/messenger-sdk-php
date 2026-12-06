using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;

namespace OcrScanner.Pdf
{
    /// <summary>Result of decoding a stream's general-purpose filters.</summary>
    public sealed class DecodedStream
    {
        public byte[] Data;
        /// <summary>An image codec left for the image decoder (DCTDecode, CCITTFaxDecode, JPXDecode, JBIG2Decode) or null.</summary>
        public string ImageFilter;
        public PdfDictionary ImageFilterParms;
    }

    /// <summary>Implements the PDF stream filters in plain C#.</summary>
    public static class PdfFilters
    {
        public static DecodedStream Decode(PdfDocument doc, PdfDictionary dict, byte[] data)
        {
            object filterObj = doc.Resolve(dict.Get("Filter") ?? dict.Get("F"));
            object parmsObj = doc.Resolve(dict.Get("DecodeParms") ?? dict.Get("DP"));

            var filters = new List<string>();
            var parms = new List<PdfDictionary>();
            if (filterObj is PdfName)
            {
                filters.Add(((PdfName)filterObj).Value);
                parms.Add(doc.Resolve(parmsObj is PdfArray ? (((PdfArray)parmsObj).Count > 0 ? ((PdfArray)parmsObj)[0] : null) : parmsObj) as PdfDictionary);
            }
            else if (filterObj is PdfArray)
            {
                var arr = (PdfArray)filterObj;
                var parr = parmsObj as PdfArray;
                for (int i = 0; i < arr.Count; i++)
                {
                    filters.Add(PdfValue.NameOf(doc.Resolve(arr[i])));
                    object p = parr != null && i < parr.Count ? parr[i] : (i == 0 ? parmsObj as PdfDictionary : null);
                    parms.Add(doc.Resolve(p) as PdfDictionary);
                }
            }

            var result = new DecodedStream { Data = data };
            for (int i = 0; i < filters.Count; i++)
            {
                string f = filters[i];
                PdfDictionary p = parms[i];
                switch (f)
                {
                    case "FlateDecode":
                    case "Fl":
                        result.Data = ApplyPredictor(Inflate(result.Data), p);
                        break;
                    case "LZWDecode":
                    case "LZW":
                        int early = p == null ? 1 : PdfValue.ToInt(p.Get("EarlyChange"), 1);
                        result.Data = ApplyPredictor(Lzw(result.Data, early), p);
                        break;
                    case "ASCIIHexDecode":
                    case "AHx":
                        result.Data = AsciiHex(result.Data);
                        break;
                    case "ASCII85Decode":
                    case "A85":
                        result.Data = Ascii85(result.Data);
                        break;
                    case "RunLengthDecode":
                    case "RL":
                        result.Data = RunLength(result.Data);
                        break;
                    case "Crypt":
                        break; // Identity crypt filter; document-level decryption already applied.
                    case "DCTDecode":
                    case "DCT":
                    case "CCITTFaxDecode":
                    case "CCF":
                    case "JPXDecode":
                    case "JBIG2Decode":
                        result.ImageFilter = f == "DCT" ? "DCTDecode" : f == "CCF" ? "CCITTFaxDecode" : f;
                        result.ImageFilterParms = p;
                        return result; // image codecs are always last
                    default:
                        throw new NotSupportedException("Unsupported PDF filter: " + f);
                }
            }
            return result;
        }

        /// <summary>zlib/deflate. Tolerates missing headers and truncated data (returns what decodes).</summary>
        public static byte[] Inflate(byte[] data)
        {
            if (data.Length < 2) return new byte[0];
            int offset = 0;
            // zlib header: CMF (deflate = 8 in low nibble) and FLG with (CMF*256+FLG) % 31 == 0.
            if ((data[0] & 0x0F) == 8 && ((data[0] << 8) | data[1]) % 31 == 0)
            {
                offset = 2;
                if ((data[1] & 0x20) != 0) offset += 4; // preset dictionary id (rare)
            }

            var output = new MemoryStream();
            try
            {
                using (var input = new MemoryStream(data, offset, data.Length - offset))
                using (var deflate = new DeflateStream(input, CompressionMode.Decompress))
                {
                    var buffer = new byte[16384];
                    int n;
                    while ((n = deflate.Read(buffer, 0, buffer.Length)) > 0) output.Write(buffer, 0, n);
                }
            }
            catch (InvalidDataException)
            {
                // Corrupt or truncated stream: keep what we have (common in real-world PDFs).
            }
            catch (IOException)
            {
            }
            return output.ToArray();
        }

        public static byte[] ApplyPredictor(byte[] data, PdfDictionary parms)
        {
            if (parms == null) return data;
            int predictor = PdfValue.ToInt(parms.Get("Predictor"), 1);
            if (predictor <= 1) return data;

            int colors = PdfValue.ToInt(parms.Get("Colors"), 1);
            int bpc = PdfValue.ToInt(parms.Get("BitsPerComponent"), 8);
            int columns = PdfValue.ToInt(parms.Get("Columns"), 1);
            int rowBytes = (colors * bpc * columns + 7) / 8;
            int bpp = Math.Max(1, (colors * bpc + 7) / 8);

            if (predictor == 2)
            {
                // TIFF horizontal differencing (8-bit components only; others are very rare).
                if (bpc != 8) return data;
                var o = (byte[])data.Clone();
                for (int row = 0; row + rowBytes <= o.Length; row += rowBytes)
                    for (int i = bpp; i < rowBytes; i++)
                        o[row + i] = (byte)(o[row + i] + o[row + i - bpp]);
                return o;
            }

            // PNG predictors: every row starts with a filter-type byte.
            int rows = data.Length / (rowBytes + 1);
            var output = new byte[rows * rowBytes];
            var prev = new byte[rowBytes];
            for (int r = 0; r < rows; r++)
            {
                int src = r * (rowBytes + 1);
                int type = data[src];
                int dst = r * rowBytes;
                for (int i = 0; i < rowBytes; i++)
                {
                    int raw = data[src + 1 + i];
                    int left = i >= bpp ? output[dst + i - bpp] : 0;
                    int up = prev[i];
                    int upLeft = i >= bpp ? prev[i - bpp] : 0;
                    int v;
                    switch (type)
                    {
                        case 0: v = raw; break;
                        case 1: v = raw + left; break;
                        case 2: v = raw + up; break;
                        case 3: v = raw + ((left + up) >> 1); break;
                        case 4: v = raw + Paeth(left, up, upLeft); break;
                        default: v = raw; break;
                    }
                    output[dst + i] = (byte)v;
                }
                Buffer.BlockCopy(output, dst, prev, 0, rowBytes);
            }
            return output;
        }

        private static int Paeth(int a, int b, int c)
        {
            int p = a + b - c;
            int pa = Math.Abs(p - a), pb = Math.Abs(p - b), pc = Math.Abs(p - c);
            if (pa <= pb && pa <= pc) return a;
            return pb <= pc ? b : c;
        }

        public static byte[] Lzw(byte[] data, int earlyChange)
        {
            var output = new MemoryStream();
            var table = new List<byte[]>(4096);
            Action reset = () =>
            {
                table.Clear();
                for (int i = 0; i < 256; i++) table.Add(new[] { (byte)i });
                table.Add(null); // 256 clear
                table.Add(null); // 257 EOD
            };
            reset();

            int codeLen = 9;
            long bitBuf = 0;
            int bitCount = 0;
            byte[] prev = null;
            int pos = 0;
            while (true)
            {
                while (bitCount < codeLen && pos < data.Length)
                {
                    bitBuf = (bitBuf << 8) | data[pos++];
                    bitCount += 8;
                }
                if (bitCount < codeLen) break;
                int code = (int)((bitBuf >> (bitCount - codeLen)) & ((1 << codeLen) - 1));
                bitCount -= codeLen;

                if (code == 256)
                {
                    reset();
                    codeLen = 9;
                    prev = null;
                    continue;
                }
                if (code == 257) break;

                byte[] entry;
                if (code < table.Count && table[code] != null)
                {
                    entry = table[code];
                    if (prev != null) table.Add(Concat(prev, entry[0]));
                }
                else if (prev != null)
                {
                    entry = Concat(prev, prev[0]);
                    table.Add(entry);
                }
                else
                {
                    break; // corrupt
                }
                output.Write(entry, 0, entry.Length);
                prev = entry;

                int next = table.Count + earlyChange;
                if (next >= 4096) codeLen = 12;
                else if (next >= 2048) codeLen = 12;
                else if (next >= 1024) codeLen = 11;
                else if (next >= 512) codeLen = 10;
            }
            return output.ToArray();
        }

        private static byte[] Concat(byte[] a, byte b)
        {
            var r = new byte[a.Length + 1];
            Buffer.BlockCopy(a, 0, r, 0, a.Length);
            r[a.Length] = b;
            return r;
        }

        public static byte[] AsciiHex(byte[] data)
        {
            var ms = new MemoryStream();
            int hi = -1;
            foreach (byte c in data)
            {
                if (c == '>') break;
                if (!PdfLexer.IsHex(c)) continue;
                if (hi < 0) hi = PdfLexer.HexValue(c);
                else
                {
                    ms.WriteByte((byte)(hi * 16 + PdfLexer.HexValue(c)));
                    hi = -1;
                }
            }
            if (hi >= 0) ms.WriteByte((byte)(hi * 16));
            return ms.ToArray();
        }

        public static byte[] Ascii85(byte[] data)
        {
            var ms = new MemoryStream();
            var group = new int[5];
            int n = 0;
            int i = 0;
            if (data.Length >= 2 && data[0] == '<' && data[1] == '~') i = 2;
            for (; i < data.Length; i++)
            {
                byte c = data[i];
                if (c == '~') break;
                if (PdfLexer.IsWhitespace(c)) continue;
                if (c == 'z' && n == 0)
                {
                    ms.Write(new byte[4], 0, 4);
                    continue;
                }
                if (c < '!' || c > 'u') continue;
                group[n++] = c - '!';
                if (n == 5)
                {
                    WriteGroup(ms, group, 4);
                    n = 0;
                }
            }
            if (n > 1)
            {
                for (int k = n; k < 5; k++) group[k] = 84;
                WriteGroup(ms, group, n - 1);
            }
            return ms.ToArray();
        }

        private static void WriteGroup(Stream s, int[] g, int bytes)
        {
            long v = (((((long)g[0] * 85 + g[1]) * 85 + g[2]) * 85 + g[3]) * 85) + g[4];
            for (int k = 0; k < bytes; k++) s.WriteByte((byte)(v >> (24 - 8 * k)));
        }

        public static byte[] RunLength(byte[] data)
        {
            var ms = new MemoryStream();
            int i = 0;
            while (i < data.Length)
            {
                int len = data[i++];
                if (len == 128) break;
                if (len < 128)
                {
                    int count = Math.Min(len + 1, data.Length - i);
                    ms.Write(data, i, count);
                    i += count;
                }
                else if (i < data.Length)
                {
                    byte b = data[i++];
                    for (int k = 0; k < 257 - len; k++) ms.WriteByte(b);
                }
            }
            return ms.ToArray();
        }
    }
}
