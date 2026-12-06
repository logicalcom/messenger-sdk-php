using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;

namespace OcrScanner.Address
{
    /// <summary>
    /// Every UK postcode with the streets near it and their towns (models/uk-postcodes.bin, built
    /// by training/tools/build_postcodes.py from the ONS Postcode Directory and OS Open Names).
    ///
    /// Contains OS data (c) Crown copyright and database right 2026. Contains Royal Mail data
    /// (c) Royal Mail copyright and database right 2026. Source: Office for National Statistics
    /// licensed under the Open Government Licence v.3.0.
    /// </summary>
    public sealed class UkPostcodes
    {
        public string[] Towns { get; private set; }
        public string[] StreetNames { get; private set; }
        private int[] _streetName, _streetTown;

        /// <summary>Outward codes ("SW20"), sorted.</summary>
        public string[] Districts { get; private set; }
        private readonly Dictionary<string, int> _districtIndex = new Dictionary<string, int>(StringComparer.Ordinal);
        private ushort[][] _inward;      // per district, sorted inward codes
        private int[][] _streetStart;    // per district, start of each postcode's streets in _streetIds (+1 sentinel)
        private int[][] _streetIds;      // per district, flat street indexes
        private string[][] _inwardText;  // per district, inward codes as text (built on first use)

        public int PostcodeCount { get; private set; }

        public static UkPostcodes Load(string path)
        {
            using (var fs = File.OpenRead(path))
            using (var gz = new GZipStream(fs, CompressionMode.Decompress))
            using (var br = new BinaryReader(new BufferedStream(gz, 1 << 16), Encoding.UTF8))
            {
                string magic = Encoding.ASCII.GetString(br.ReadBytes(7));
                if (magic != "UKPOST1") throw new InvalidDataException("Not a postcode file: " + path);
                var p = new UkPostcodes();
                p.Towns = ReadStrings(br);
                p.StreetNames = ReadStrings(br);
                int ns = br.ReadInt32();
                p._streetName = new int[ns];
                p._streetTown = new int[ns];
                for (int i = 0; i < ns; i++)
                {
                    p._streetName[i] = br.ReadInt32();
                    p._streetTown[i] = br.ReadInt32();
                    br.ReadInt32(); // district (not needed at run time)
                }
                int nd = br.ReadInt32();
                p.Districts = new string[nd];
                p._inward = new ushort[nd][];
                p._streetStart = new int[nd][];
                p._streetIds = new int[nd][];
                p._inwardText = new string[nd][];
                var ids = new List<int>();
                for (int d = 0; d < nd; d++)
                {
                    string outward = br.ReadString();
                    p.Districts[d] = outward;
                    p._districtIndex[outward] = d;
                    int n = br.ReadInt32();
                    var codes = new ushort[n];
                    var starts = new int[n + 1];
                    ids.Clear();
                    for (int i = 0; i < n; i++)
                    {
                        codes[i] = br.ReadUInt16();
                        int k = br.ReadByte();
                        starts[i] = ids.Count;
                        for (int j = 0; j < k; j++) ids.Add(br.ReadInt32());
                    }
                    starts[n] = ids.Count;
                    p._inward[d] = codes;
                    p._streetStart[d] = starts;
                    p._streetIds[d] = ids.ToArray();
                    p.PostcodeCount += n;
                }
                return p;
            }
        }

        private static string[] ReadStrings(BinaryReader br)
        {
            int n = br.ReadInt32();
            var a = new string[n];
            for (int i = 0; i < n; i++) a[i] = br.ReadString();
            return a;
        }

        public static ushort InwardCode(string inward)
        {
            return (ushort)((inward[0] - '0') * 676 + (inward[1] - 'A') * 26 + (inward[2] - 'A'));
        }

        public static string InwardText(ushort code)
        {
            return new string(new[] { (char)('0' + code / 676), (char)('A' + code / 26 % 26), (char)('A' + code % 26) });
        }

        /// <summary>"sw20 8bb", "SW208BB" -> "SW20 8BB"; null if it can't be a postcode.</summary>
        public static string Normalize(string text)
        {
            var sb = new StringBuilder();
            foreach (char c in text) if (char.IsLetterOrDigit(c)) sb.Append(char.ToUpperInvariant(c));
            if (sb.Length < 5 || sb.Length > 7) return null;
            string s = sb.ToString();
            string inward = s.Substring(s.Length - 3);
            if (!char.IsDigit(inward[0]) || !char.IsLetter(inward[1]) || !char.IsLetter(inward[2])) return null;
            return s.Substring(0, s.Length - 3) + " " + inward;
        }

        public int DistrictIndex(string outward)
        {
            int d;
            return _districtIndex.TryGetValue(outward, out d) ? d : -1;
        }

        private int Find(string postcode, out int district)
        {
            district = -1;
            string norm = Normalize(postcode);
            if (norm == null) return -1;
            int sp = norm.IndexOf(' ');
            district = DistrictIndex(norm.Substring(0, sp));
            if (district < 0) return -1;
            return Array.BinarySearch(_inward[district], InwardCode(norm.Substring(sp + 1)));
        }

        public bool Contains(string postcode)
        {
            int d;
            return Find(postcode, out d) >= 0;
        }

        /// <summary>Inward codes ("8BB") of every postcode in a district.</summary>
        public string[] InwardCodes(int district)
        {
            var t = _inwardText[district];
            if (t == null)
            {
                var codes = _inward[district];
                t = new string[codes.Length];
                for (int i = 0; i < codes.Length; i++) t[i] = InwardText(codes[i]);
                _inwardText[district] = t;
            }
            return t;
        }

        public sealed class Street
        {
            public string Name;
            public string Town;
        }

        /// <summary>Streets near the postcode (up to three, nearest first).</summary>
        public List<Street> StreetsOf(string postcode)
        {
            int d;
            int i = Find(postcode, out d);
            var list = new List<Street>();
            if (i < 0) return list;
            for (int k = _streetStart[d][i]; k < _streetStart[d][i + 1]; k++) list.Add(StreetAt(_streetIds[d][k]));
            return list;
        }

        /// <summary>
        /// Streets of every postcode in the same sector ("SW20 8"), most frequent first: the street
        /// on an envelope is nearly always among them even when it isn't one of the postcode's three.
        /// </summary>
        public List<Street> StreetsOfSector(string postcode)
        {
            string norm = Normalize(postcode);
            var list = new List<Street>();
            if (norm == null) return list;
            int sp = norm.IndexOf(' ');
            int d = DistrictIndex(norm.Substring(0, sp));
            if (d < 0) return list;
            int digit = norm[sp + 1] - '0';
            var counts = new Dictionary<int, int>();
            var codes = _inward[d];
            for (int i = 0; i < codes.Length; i++)
            {
                if (codes[i] / 676 != digit) continue;
                for (int k = _streetStart[d][i]; k < _streetStart[d][i + 1]; k++)
                {
                    int sid = _streetIds[d][k];
                    int c;
                    counts.TryGetValue(sid, out c);
                    counts[sid] = c + 1;
                }
            }
            foreach (var kv in counts.OrderByDescending(kv => kv.Value)) list.Add(StreetAt(kv.Key));
            return list;
        }

        /// <summary>Towns and villages of a district, most frequent first.</summary>
        public List<string> TownsOfDistrict(string outward)
        {
            int d = DistrictIndex(outward);
            var result = new List<string>();
            if (d < 0) return result;
            var counts = new Dictionary<int, int>();
            foreach (int sid in _streetIds[d])
            {
                int t = _streetTown[sid];
                if (t < 0) continue;
                int c;
                counts.TryGetValue(t, out c);
                counts[t] = c + 1;
            }
            foreach (var kv in counts.OrderByDescending(kv => kv.Value)) result.Add(Towns[kv.Key]);
            return result;
        }

        private Street StreetAt(int sid)
        {
            int t = _streetTown[sid];
            return new Street { Name = StreetNames[_streetName[sid]], Town = t >= 0 ? Towns[t] : null };
        }
    }
}
