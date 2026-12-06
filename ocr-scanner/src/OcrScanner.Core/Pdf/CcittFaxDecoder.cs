using System;
using System.Collections.Generic;

namespace OcrScanner.Pdf
{
    /// <summary>
    /// CCITT Group 3 (1-D and 2-D) and Group 4 fax decoder (ITU-T T.4 / T.6), as used by the
    /// PDF CCITTFaxDecode filter.
    /// </summary>
    public static class CcittFaxDecoder
    {
        /// <summary>Decodes to one byte per pixel: 1 = black, 0 = white.</summary>
        public static byte[] Decode(byte[] data, int k, int columns, int rows, bool byteAlign, out int decodedRows)
        {
            var reader = new BitReader(data);
            var output = new List<byte[]>();
            int[] reference = new[] { columns, columns };
            int maxRows = rows > 0 ? rows : int.MaxValue;

            while (output.Count < maxRows && !reader.AtEnd)
            {
                bool twoD;
                if (k < 0)
                {
                    if (byteAlign) reader.AlignToByte();
                    if (reader.PeekEol())
                    {
                        break; // EOFB
                    }
                    twoD = true;
                }
                else
                {
                    if (byteAlign) reader.AlignToByte();
                    bool sawEol = reader.SkipEol();
                    if (sawEol && reader.PeekEol()) break; // RTC (several EOLs)
                    if (reader.AtEnd) break;
                    twoD = k > 0 && reader.ReadBit() == 0;
                }

                int[] transitions;
                try
                {
                    transitions = twoD ? Decode2DLine(reader, reference, columns) : Decode1DLine(reader, columns);
                }
                catch (InvalidOperationException)
                {
                    break; // corrupt data: keep the rows decoded so far
                }

                var row = new byte[columns];
                for (int i = 0; i + 1 < transitions.Length; i += 2)
                {
                    int start = Math.Max(0, transitions[i]);
                    int end = Math.Min(columns, transitions[i + 1]);
                    for (int x = start; x < end; x++) row[x] = 1;
                }
                output.Add(row);

                var refList = new List<int>(transitions.Length + 2);
                foreach (int t in transitions) if (t < columns) refList.Add(t);
                refList.Add(columns);
                refList.Add(columns);
                reference = refList.ToArray();
            }

            decodedRows = output.Count;
            var result = new byte[columns * output.Count];
            for (int r = 0; r < output.Count; r++) Buffer.BlockCopy(output[r], 0, result, r * columns, columns);
            return result;
        }

        // Transition lists hold the positions where colour changes: [black start, white start, ...].

        private static int[] Decode1DLine(BitReader reader, int columns)
        {
            var t = new List<int>();
            int pos = 0;
            bool white = true;
            while (pos < columns)
            {
                int run = ReadRun(reader, white);
                pos += run;
                t.Add(Math.Min(pos, columns));
                white = !white;
            }
            // Ensure the list ends in white (even count of transitions = closed black runs).
            if (t.Count % 2 == 1) t.Add(columns);
            // First element must be a black start: a leading white run of 0 is expected in the data.
            return t.ToArray();
        }

        private static int[] Decode2DLine(BitReader reader, int[] reference, int columns)
        {
            var t = new List<int>();
            int a0 = -1;
            bool white = true; // colour of a0
            int guard = 0;
            while (a0 < columns)
            {
                if (++guard > columns * 4 + 16) throw new InvalidOperationException("CCITT decode loop");
                int mode = ReadMode(reader);

                // b1: first changing element on the reference line right of a0 with the opposite colour of a0.
                // Even indexes in a transition list start black runs.
                int i = 0;
                while (i < reference.Length && (reference[i] <= a0 || (i % 2 == 0) != white)) i++;
                int b1 = i < reference.Length ? reference[i] : columns;
                int b2 = i + 1 < reference.Length ? reference[i + 1] : columns;

                if (mode == ModePass)
                {
                    if (!white)
                    {
                        // Black continues to b2; no transition added.
                    }
                    a0 = b2;
                }
                else if (mode == ModeHorizontal)
                {
                    int start = Math.Max(a0, 0);
                    int run1 = ReadRun(reader, white);
                    int run2 = ReadRun(reader, !white);
                    int a1 = start + run1;
                    int a2 = a1 + run2;
                    t.Add(Math.Min(a1, columns));
                    t.Add(Math.Min(a2, columns));
                    a0 = a2;
                }
                else
                {
                    int delta = mode; // vertical: -3..3
                    int a1 = Math.Max(0, Math.Min(columns, b1 + delta));
                    if (a1 < a0) a1 = Math.Max(a0, 0);
                    t.Add(a1);
                    a0 = a1;
                    white = !white;
                }
            }
            if (t.Count % 2 == 1) t.Add(columns);
            return t.ToArray();
        }

        private const int ModePass = 100;
        private const int ModeHorizontal = 101;

        private static int ReadMode(BitReader r)
        {
            if (r.ReadBit() == 1) return 0;                     // V0: 1
            int b = r.ReadBit();
            int c = r.ReadBit();
            if (b == 1) return c == 1 ? 1 : -1;               // VR1: 011, VL1: 010
            if (c == 1) return ModeHorizontal;                // H: 001
            if (r.ReadBit() == 1) return ModePass;            // P: 0001
            // 0000...
            int e = r.ReadBit();
            int f = r.ReadBit();
            if (e == 1) return f == 1 ? 2 : -2;               // VR2: 000011, VL2: 000010
            if (f == 1) return r.ReadBit() == 1 ? 3 : -3;     // VR3: 0000011, VL3: 0000010
            throw new InvalidOperationException("Unsupported CCITT mode code (extension or EOL inside line).");
        }

        private static int ReadRun(BitReader r, bool white)
        {
            int total = 0;
            while (true)
            {
                int run = ReadCode(r, white);
                total += run;
                if (run < 64) return total;
            }
        }

        private static int ReadCode(BitReader r, bool white)
        {
            Dictionary<int, int> table = white ? WhiteCodes : BlackCodes;
            for (int len = 2; len <= 13; len++)
            {
                int code = r.Peek(len);
                int run;
                if (table.TryGetValue((len << 16) | code, out run))
                {
                    r.Skip(len);
                    return run;
                }
            }
            throw new InvalidOperationException("Invalid CCITT run-length code.");
        }

        // ------------------------------------------------------------------ code tables

        // Declared before the tables below: static fields initialise in source order.
        private static readonly string[] ExtendedMakeup =
        {
            "00000001000", "00000001100", "00000001101", "000000010010", "000000010011", "000000010100", "000000010101",
            "000000010110", "000000010111", "000000011100", "000000011101", "000000011110", "000000011111"
        };

        private static readonly Dictionary<int, int> WhiteCodes = BuildTable(new[]
        {
            "00110101", "000111", "0111", "1000", "1011", "1100", "1110", "1111", "10011", "10100",
            "00111", "01000", "001000", "000011", "110100", "110101", "101010", "101011", "0100111", "0001100",
            "0001000", "0010111", "0000011", "0000100", "0101000", "0101011", "0010011", "0100100", "0011000", "00000010",
            "00000011", "00011010", "00011011", "00010010", "00010011", "00010100", "00010101", "00010110", "00010111", "00101000",
            "00101001", "00101010", "00101011", "00101100", "00101101", "00000100", "00000101", "00001010", "00001011", "01010010",
            "01010011", "01010100", "01010101", "00100100", "00100101", "01011000", "01011001", "01011010", "01011011", "01001010",
            "01001011", "00110010", "00110011", "00110100"
        }, new[]
        {
            "11011", "10010", "010111", "0110111", "00110110", "00110111", "01100100", "01100101", "01101000", "01100111",
            "011001100", "011001101", "011010010", "011010011", "011010100", "011010101", "011010110", "011010111", "011011000", "011011001",
            "011011010", "011011011", "010011000", "010011001", "010011010", "011000", "010011011"
        });

        private static readonly Dictionary<int, int> BlackCodes = BuildTable(new[]
        {
            "0000110111", "010", "11", "10", "011", "0011", "0010", "00011", "000101", "000100",
            "0000100", "0000101", "0000111", "00000100", "00000111", "000011000", "0000010111", "0000011000", "0000001000", "00001100111",
            "00001101000", "00001101100", "00000110111", "00000101000", "00000010111", "00000011000", "000011001010", "000011001011", "000011001100", "000011001101",
            "000001101000", "000001101001", "000001101010", "000001101011", "000011010010", "000011010011", "000011010100", "000011010101", "000011010110", "000011010111",
            "000001101100", "000001101101", "000011011010", "000011011011", "000001010100", "000001010101", "000001010110", "000001010111", "000001100100", "000001100101",
            "000001010010", "000001010011", "000000100100", "000000110111", "000000111000", "000000100111", "000000101000", "000001011000", "000001011001", "000000101011",
            "000000101100", "000001011010", "000001100110", "000001100111"
        }, new[]
        {
            "0000001111", "000011001000", "000011001001", "000001011011", "000000110011", "000000110100", "000000110101", "0000001101100", "0000001101101", "0000001001010",
            "0000001001011", "0000001001100", "0000001001101", "0000001110010", "0000001110011", "0000001110100", "0000001110101", "0000001110110", "0000001110111", "0000001010010",
            "0000001010011", "0000001010100", "0000001010101", "0000001011010", "0000001011011", "0000001100100", "0000001100101"
        });


        private static Dictionary<int, int> BuildTable(string[] terminating, string[] makeup)
        {
            var d = new Dictionary<int, int>();
            for (int i = 0; i < terminating.Length; i++) d[Key(terminating[i])] = i;
            for (int i = 0; i < makeup.Length; i++) d[Key(makeup[i])] = (i + 1) * 64;
            for (int i = 0; i < ExtendedMakeup.Length; i++) d[Key(ExtendedMakeup[i])] = 1792 + i * 64;
            return d;
        }

        private static int Key(string bits)
        {
            return (bits.Length << 16) | Convert.ToInt32(bits, 2);
        }

        /// <summary>Exposed for self-tests: true if no code in either table is a prefix of another.</summary>
        public static bool TablesArePrefixFree()
        {
            foreach (var table in new[] { WhiteCodes, BlackCodes })
            {
                var codes = new List<string>();
                foreach (int key in table.Keys)
                {
                    int len = key >> 16;
                    codes.Add(Convert.ToString(key & 0xFFFF, 2).PadLeft(len, '0'));
                }
                foreach (var a in codes)
                    foreach (var b in codes)
                        if (a != b && b.StartsWith(a, StringComparison.Ordinal)) return false;
            }
            return true;
        }

        private sealed class BitReader
        {
            private readonly byte[] _data;
            private long _bit;

            public BitReader(byte[] data) { _data = data; }

            public bool AtEnd { get { return _bit >= (long)_data.Length * 8; } }

            public int ReadBit()
            {
                if (AtEnd) throw new InvalidOperationException("End of CCITT data.");
                int b = (_data[_bit >> 3] >> (7 - (int)(_bit & 7))) & 1;
                _bit++;
                return b;
            }

            /// <summary>Next n bits as an integer (zeros past the end).</summary>
            public int Peek(int n)
            {
                int v = 0;
                for (int i = 0; i < n; i++)
                {
                    long p = _bit + i;
                    int b = p >= (long)_data.Length * 8 ? 0 : (_data[p >> 3] >> (7 - (int)(p & 7))) & 1;
                    v = (v << 1) | b;
                }
                return v;
            }

            public void Skip(int n) { _bit += n; }

            public void AlignToByte() { _bit = (_bit + 7) & ~7L; }

            public bool PeekEol()
            {
                return Peek(12) == 1;
            }

            /// <summary>Skips fill bits and an EOL code if present.</summary>
            public bool SkipEol()
            {
                // EOL = at least 11 zeros followed by a 1 (fill bits may add more zeros).
                long save = _bit;
                int zeros = 0;
                while (!AtEnd && Peek(1) == 0 && zeros < 64)
                {
                    _bit++;
                    zeros++;
                }
                if (zeros >= 11 && !AtEnd && Peek(1) == 1)
                {
                    _bit++;
                    return true;
                }
                _bit = save;
                return false;
            }
        }
    }
}
