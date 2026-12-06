using System;
using System.Collections.Generic;
using System.Linq;
using OcrScanner.Recognition;

namespace OcrScanner.Address
{
    /// <summary>
    /// Finds the UK address on an envelope. The postcode is looked up rather than read: every real
    /// postcode is scored against what the line model saw (not against its best guess), so a
    /// badly written character is fixed by the database. The postcode then narrows the street to
    /// the streets of its sector and the town to the towns of its district.
    ///
    /// All scores are best-path (Viterbi) log-probabilities over the model's column outputs, so a
    /// candidate can be compared with the model's own unconstrained best reading of the same ink:
    /// the gap between the two says how much the candidate had to "overrule" the model.
    /// </summary>
    public sealed class AddressMatcher
    {
        private readonly UkPostcodes _db;

        /// <summary>A postcode is accepted when it costs at most this much (nats) plus <see cref="PostcodePerChar"/> per character over the model's own reading.</summary>
        public double PostcodeSlack = 2.0;
        public double PostcodePerChar = 1.2;
        public double NameSlack = 1.5;
        public double NamePerChar = 0.6;
        /// <summary>Postcodes within this many nats of the best fit are reconsidered once the street and town are known.</summary>
        public double CandidateRange = 12.0;
        public int MaxCandidates = 40;

        private static readonly bool Debug = Environment.GetEnvironmentVariable("OCR_DEBUG_ADDRESS") == "1";
        private const int Space = 1; // class id of ' '

        private readonly int[][] _districtTargets;

        public AddressMatcher(UkPostcodes db)
        {
            _db = db;
            _districtTargets = db.Districts.Select(d => LineCharacters.ToTarget(d)).ToArray();
        }

        // ---------------------------------------------------------------- folded log-probs

        /// <summary>A line's log-probs with look-alike classes merged (best of the group).</summary>
        private sealed class Folded
        {
            public float[] Lp;
            public int T, K;
            /// <summary>Prefix sums of the best class per column: the model's unconstrained best path.</summary>
            public double[] Greedy;

            public double Best(int t0, int t1) { return Greedy[t1] - Greedy[t0]; }
        }

        private static readonly int[][] CaseGroups = BuildGroups(false);
        private static readonly int[][] PostcodeGroups = BuildGroups(true);

        private static int[][] BuildGroups(bool postcode)
        {
            string labels = LineCharacters.Labels;
            var groups = new List<int[]>();
            var used = new HashSet<char>();
            if (postcode)
            {
                foreach (var g in new[] { "O0oQD", "I1lij|", "S5s", "Z2z", "B8" })
                {
                    var ids = g.Where(c => labels.IndexOf(c) >= 0).Select(c => labels.IndexOf(c) + 1).ToArray();
                    groups.Add(ids);
                    foreach (char c in g) used.Add(c);
                }
            }
            for (char u = 'A'; u <= 'Z'; u++)
            {
                char l = char.ToLowerInvariant(u);
                if (used.Contains(u) || used.Contains(l)) continue;
                groups.Add(new[] { labels.IndexOf(u) + 1, labels.IndexOf(l) + 1 });
            }
            return groups.ToArray();
        }

        private static Folded Fold(LineReading r, int[][] groups)
        {
            int T = r.Columns, K = r.Classes;
            var lp = (float[])r.LogProbs.Clone();
            var greedy = new double[T + 1];
            for (int t = 0; t < T; t++)
            {
                int row = t * K;
                foreach (var g in groups)
                {
                    float m = float.NegativeInfinity;
                    foreach (int k in g) if (lp[row + k] > m) m = lp[row + k];
                    foreach (int k in g) lp[row + k] = m;
                }
                float best = float.NegativeInfinity;
                for (int k = 0; k < K; k++) if (lp[row + k] > best) best = lp[row + k];
                greedy[t + 1] = greedy[t] + best;
            }
            return new Folded { Lp = lp, T = T, K = K, Greedy = greedy };
        }

        // ---------------------------------------------------------------- CTC best path

        /// <summary>
        /// Best-path log-probability of <paramref name="target"/> (optionally followed by a space)
        /// for every end position. Forward: ends[i] covers columns t0..t0+i. Reverse: the target is
        /// matched right to left, optionally preceded by a space, and ends[i] covers columns
        /// t1-1-i..t1-1.
        /// </summary>
        private static float[] Ends(Folded f, int t0, int t1, int[] target, bool reverse, bool optionalSpace)
        {
            int n = t1 - t0;
            int L = target.Length + (optionalSpace ? 1 : 0);
            var lab = new int[L];
            for (int i = 0; i < target.Length; i++) lab[i] = reverse ? target[target.Length - 1 - i] : target[i];
            if (optionalSpace) lab[L - 1] = Space;
            int S = 2 * L + 1;
            var prev = new float[S];
            var cur = new float[S];
            var ends = new float[Math.Max(n, 0)];
            float ninf = float.NegativeInfinity;
            int lt = target.Length;
            var lp = f.Lp;
            int K = f.K;
            for (int i = 0; i < n; i++)
            {
                int row = (reverse ? t1 - 1 - i : t0 + i) * K;
                int sMax = Math.Min(S - 1, 2 * i + 1);
                for (int s = 0; s <= sMax; s++)
                {
                    float a;
                    if (i == 0) a = s <= 1 ? 0f : ninf;
                    else
                    {
                        a = prev[s];
                        if (s > 0 && prev[s - 1] > a) a = prev[s - 1];
                        if (s > 1 && (s & 1) == 1 && lab[s >> 1] != lab[(s >> 1) - 1] && prev[s - 2] > a) a = prev[s - 2];
                    }
                    cur[s] = a == ninf ? ninf : a + lp[row + ((s & 1) == 0 ? 0 : lab[s >> 1])];
                }
                for (int s = sMax + 1; s < S; s++) cur[s] = ninf;
                float e = Math.Max(cur[2 * lt - 1], cur[2 * lt]);
                if (optionalSpace) e = Math.Max(e, Math.Max(cur[2 * lt + 1], cur[2 * lt + 2]));
                ends[i] = e;
                var tmp = prev; prev = cur; cur = tmp;
            }
            return ends;
        }

        // ---------------------------------------------------------------- postcode

        private sealed class PostcodeHit
        {
            public string Postcode;
            public double Score, Margin, Confidence;
            public LineReading Reading;
            public int FirstWord, LastWord;
            public int T0, T1;
            /// <summary>Other postcodes that nearly fit the writing, best first (the street and town decide between them).</summary>
            public List<KeyValuePair<string, double>> Candidates;
        }

        private sealed class Window
        {
            public LineReading Reading;
            public Folded F;
            public int FirstWord, LastWord, T0, T1;
        }

        private IEnumerable<Window> PostcodeWindows(LineReading r, Folded f)
        {
            int nw = r.Words.Count;
            for (int a = 0; a < nw; a++)
            {
                int chars = 0;
                for (int b = a; b < nw && b < a + 3; b++)
                {
                    foreach (char c in r.Words[b].Text) if (char.IsLetterOrDigit(c)) chars++;
                    if (chars > 9) break;
                    if (chars < 4) continue;
                    yield return new Window
                    {
                        Reading = r, F = f, FirstWord = a, LastWord = b,
                        T0 = Math.Max(0, r.Words[a].StartColumn - 1),
                        T1 = Math.Min(r.Columns, r.Words[b].EndColumn + 2)
                    };
                }
            }
        }

        private List<PostcodeHit> FindPostcodes(List<LineReading> readings)
        {
            var districtTargets = _districtTargets;
            var windows = new List<Window>();
            foreach (var r in readings)
            {
                if (r.Columns < 6) continue;
                var f = Fold(r, PostcodeGroups);
                windows.AddRange(PostcodeWindows(r, f));
            }
            // Windows are independent: score them on all cores, longest first.
            windows.Sort((x, y) => (y.T1 - y.T0).CompareTo(x.T1 - x.T0));
            var found = new PostcodeHit[windows.Count];
            System.Threading.Tasks.Parallel.For(0, windows.Count, i => found[i] = ScoreWindow(windows[i], districtTargets));
            var hits = found.Where(h => h != null).ToList();
            // Overlapping windows find the same postcode: keep the best of each.
            return hits.GroupBy(h => h.Postcode + "|" + h.Reading.GetHashCode())
                       .Select(g => g.OrderByDescending(h => h.Score).First())
                       .OrderBy(h => h.Margin).ToList();
        }

        private PostcodeHit ScoreWindow(Window w, int[][] districtTargets)
        {
            var f = w.F;
            int t0 = w.T0, t1 = w.T1, n = t1 - t0;
            if (n < 5) return null;
            double greedy = f.Best(t0, t1);

            // Districts, ranked by an upper bound: outward exact, inward as good as the model's best.
            var bound = new List<KeyValuePair<int, float>>();
            var outEnds = new float[districtTargets.Length][];
            for (int d = 0; d < districtTargets.Length; d++)
            {
                var tg = districtTargets[d];
                if (tg == null || 2 * tg.Length + 3 > n) continue;
                var ends = Ends(f, t0, t1, tg, false, true);
                float b = float.NegativeInfinity;
                for (int i = 0; i + 1 < n; i++)
                {
                    if (ends[i] == float.NegativeInfinity) continue;
                    float v = ends[i] + (float)f.Best(t0 + i + 1, t1);
                    if (v > b) b = v;
                }
                if (b == float.NegativeInfinity) continue;
                outEnds[d] = ends;
                bound.Add(new KeyValuePair<int, float>(d, b));
            }
            bound.Sort((x, y) => y.Value.CompareTo(x.Value));

            var inwardCache = new Dictionary<string, float[]>();
            double best = double.NegativeInfinity;
            string bestCode = null;
            var all = new List<KeyValuePair<string, double>>();
            int examined = 0;
            foreach (var kv in bound)
            {
                if (kv.Value < best - CandidateRange || examined >= 25) break;
                examined++;
                int d = kv.Key;
                var oe = outEnds[d];
                string outward = _db.Districts[d];
                foreach (string inward in _db.InwardCodes(d))
                {
                    float[] ie;
                    if (!inwardCache.TryGetValue(inward, out ie))
                    {
                        ie = Ends(f, t0, t1, LineCharacters.ToTarget(inward), true, false);
                        inwardCache[inward] = ie;
                    }
                    double s = double.NegativeInfinity;
                    for (int c = t0; c <= t1 - 2; c++)
                    {
                        float a = oe[c - t0], b = ie[t1 - 2 - c];
                        if (a + b > s) s = a + b;
                    }
                    if (s < best - CandidateRange) continue;
                    all.Add(new KeyValuePair<string, double>(outward + " " + inward, s));
                    if (s > best) { best = s; bestCode = outward + " " + inward; }
                }
            }
            all.Sort((x, y) => y.Value.CompareTo(x.Value));
            double second = all.Count > 1 ? all[1].Value : double.NegativeInfinity;
            var candidates = all.Where(c => c.Value >= best - CandidateRange).Take(MaxCandidates).ToList();
            if (bestCode == null) return null;
            int chars = bestCode.Length - 1;
            double margin = greedy - best;
            if (margin > PostcodeSlack + PostcodePerChar * chars) return null;
            double sep = double.IsNegativeInfinity(second) ? 10 : best - second;
            double conf = Math.Exp(-margin / chars) / (1 + Math.Exp(-sep));
            return new PostcodeHit
            {
                Postcode = bestCode, Score = best, Margin = margin, Confidence = conf, Candidates = candidates,
                Reading = w.Reading, FirstWord = w.FirstWord, LastWord = w.LastWord, T0 = t0, T1 = t1
            };
        }

        // ---------------------------------------------------------------- names (street, town)

        private sealed class NameHit
        {
            public string Name, Written;
            public string Prefix;   // what was read before it on the line (house number etc.)
            public double Margin;
        }

        private static readonly string[][] Abbreviations =
        {
            new[] { "Road", "Rd" }, new[] { "Street", "St" }, new[] { "Avenue", "Ave" }, new[] { "Drive", "Dr" },
            new[] { "Close", "Cl" }, new[] { "Crescent", "Cres" }, new[] { "Gardens", "Gdns" }, new[] { "Place", "Pl" },
            new[] { "Terrace", "Terr" }, new[] { "Lane", "Ln" }, new[] { "Court", "Ct" }, new[] { "Square", "Sq" },
            new[] { "Grove", "Gr" }, new[] { "Park", "Pk" }
        };

        private static IEnumerable<string> Variants(string name)
        {
            yield return name;
            foreach (var ab in Abbreviations)
            {
                if (name.EndsWith(" " + ab[0], StringComparison.OrdinalIgnoreCase))
                {
                    string stem = name.Substring(0, name.Length - ab[0].Length);
                    yield return stem + ab[1];
                    yield return stem + ab[1] + ".";
                }
            }
        }

        /// <summary>Best of <paramref name="names"/> as the end of columns [0, t1) of a line, with whatever comes before it kept as read.</summary>
        private NameHit MatchSuffix(LineReading r, Folded f, int t1, IEnumerable<string> names)
        {
            if (t1 < 3) return null;
            double greedy = f.Best(0, t1);
            NameHit best = null;
            double bestScore = double.NegativeInfinity;
            foreach (string name in names)
            {
                foreach (string v in Variants(name))
                {
                    var tg = LineCharacters.ToTarget(v);
                    if (tg == null || tg.Length == 0 || 2 * tg.Length - 1 > t1) continue;
                    var ends = Ends(f, 0, t1, tg, true, true);
                    for (int i = 0; i < t1; i++)
                    {
                        if (ends[i] == float.NegativeInfinity) continue;
                        int start = t1 - 1 - i;
                        double s = ends[i] + f.Best(0, start);
                        if (s > bestScore)
                        {
                            bestScore = s;
                            best = new NameHit { Name = name, Written = v, Prefix = PrefixText(r, start), Margin = greedy - s };
                        }
                    }
                }
            }
            if (best == null) return null;
            int len = best.Written.Length;
            return best.Margin <= NameSlack + NamePerChar * len ? best : null;
        }

        private static string PrefixText(LineReading r, int column)
        {
            var d = r.Decoding;
            int n = 0;
            while (n < d.Text.Length && d.EndColumns[n] < column) n++;
            return d.Text.Substring(0, n).Trim().TrimEnd(',');
        }

        private static bool MostlyUpper(string s)
        {
            int up = s.Count(char.IsUpper), low = s.Count(char.IsLower);
            return up > 2 * low;
        }

        // ---------------------------------------------------------------- the address block

        /// <summary>The address on the page, or null if no valid postcode was found.</summary>
        public PostalAddress Find(List<LineReading> readings, int pageWidth = 0, int pageHeight = 0)
        {
            if (readings.Count == 0) return null;
            var hits = FindPostcodes(readings);
            if (hits.Count == 0) return null;

            // Several postcodes (sender and recipient): prefer the bigger writing nearer the middle.
            Func<PostcodeHit, double> weight = h =>
            {
                var b = h.Reading.Line.Box;
                double centre = 0;
                if (pageWidth > 0 && pageHeight > 0)
                {
                    double dx = (b.X + b.Width / 2.0) / pageWidth - 0.5, dy = (b.Y + b.Height / 2.0) / pageHeight - 0.5;
                    centre = Math.Sqrt(dx * dx + dy * dy);
                }
                return h.Reading.CharHeight * (1 - centre) * (0.5 + h.Confidence);
            };
            var chosen = hits.Take(4).OrderByDescending(weight).First();
            return Build(chosen, readings);
        }

        private PostalAddress Build(PostcodeHit pc, List<LineReading> readings)
        {
            // Walk up from the postcode line collecting the lines of the block.
            var block = new List<LineReading> { pc.Reading };
            double h = Math.Max(4, pc.Reading.CharHeight);
            var current = pc.Reading;
            int left = current.Line.Box.X, right = current.Line.Box.X + current.Line.Box.Width;
            while (block.Count < 8)
            {
                var cb = current.Line.Box;
                LineReading next = null;
                double nextGap = double.MaxValue;
                foreach (var r in readings)
                {
                    if (block.Contains(r)) continue;
                    var b = r.Line.Box;
                    double gap = cb.Y - (b.Y + b.Height);
                    if (gap < -0.5 * h || gap > 2.2 * h) continue;
                    if (b.Y >= cb.Y) continue;
                    // Left-aligned or overlapping the block horizontally.
                    bool aligned = Math.Abs(b.X - left) < 4 * h || (b.X < right && b.X + b.Width > left);
                    if (!aligned) continue;
                    if (r.CharHeight > 2.2 * h || r.CharHeight < 0.4 * h) continue;
                    if (gap < nextGap) { nextGap = gap; next = r; }
                }
                if (next == null) break;
                block.Add(next);
                current = next;
                left = Math.Min(left, next.Line.Box.X);
                right = Math.Max(right, next.Line.Box.X + next.Line.Box.Width);
            }
            block.Reverse();

            int pcIndex = block.Count - 1;
            var folded = block.Select(r => Fold(r, CaseGroups)).ToList();
            int pcStart = pc.Reading.Words[pc.FirstWord].StartColumn;

            // Decide between postcodes that fit the writing nearly as well, using the street and
            // town each of them implies: the database knows which streets belong to which postcode.
            var townCache = new Dictionary<string, TownFit>();
            var streetCache = new Dictionary<string, StreetFit>();
            string bestPc = pc.Postcode;
            TownFit bestTown = null;
            StreetFit bestStreet = null;
            double bestJoint = double.NegativeInfinity;
            var candidates = pc.Candidates != null && pc.Candidates.Count > 0
                ? pc.Candidates : new List<KeyValuePair<string, double>> { new KeyValuePair<string, double>(pc.Postcode, pc.Score) };
            foreach (var cand in candidates)
            {
                string code = cand.Key;
                string outward = code.Substring(0, code.IndexOf(' '));
                string sector = code.Substring(0, code.Length - 2);
                TownFit town;
                if (!townCache.TryGetValue(outward, out town))
                {
                    if (townCache.Count >= 6) continue;
                    town = FitTown(block, folded, pc, pcStart, outward);
                    townCache[outward] = town;
                }
                StreetFit street;
                string skey = sector + "|" + (town.Line >= 0 ? town.Line : pcIndex);
                if (!streetCache.TryGetValue(skey, out street))
                {
                    if (streetCache.Count >= 10) continue;
                    street = FitStreet(block, folded, code, (town.Line >= 0 ? town.Line : pcIndex) - 1);
                    streetCache[skey] = street;
                }
                double joint = cand.Value
                    - (town.Hit != null ? town.Hit.Margin : MissingNamePenalty)
                    - (street.Hit != null ? street.Hit.Margin : MissingNamePenalty);
                if (street.Hit != null && _db.StreetsOf(code).Any(x => string.Equals(x.Name, street.Hit.Name, StringComparison.OrdinalIgnoreCase)))
                    joint += PostcodeStreetBonus;
                if (Debug) Console.Error.WriteLine("  cand " + code + " fit " + cand.Value.ToString("0.0") + " town " + (town.Hit != null ? town.Hit.Name + " " + town.Hit.Margin.ToString("0.0") : "-") +
                    " street " + (street.Hit != null ? street.Hit.Name + " " + street.Hit.Margin.ToString("0.0") : "-") + " joint " + joint.ToString("0.0"));
                if (joint > bestJoint) { bestJoint = joint; bestPc = code; bestTown = town; bestStreet = street; }
            }

            var lines = block.Select(r => r.Line.Text).ToList();
            string pcPrefix = string.Join(" ", pc.Reading.Words.Take(pc.FirstWord).Select(w => w.Text)).TrimEnd(',');
            var result = new PostalAddress
            {
                Postcode = bestPc,
                PostcodeConfidence = bestPc == pc.Postcode ? pc.Confidence : pc.Confidence * 0.8,
                Box = Union(block.Select(r => r.Line.Box))
            };
            if (bestTown != null && bestTown.Hit != null)
            {
                var hit = bestTown.Hit;
                result.Town = hit.Name;
                if (bestTown.Line == pcIndex)
                {
                    string written = MostlyUpper(pcPrefix) ? hit.Written.ToUpperInvariant() : hit.Written;
                    pcPrefix = (hit.Prefix.Length > 0 ? hit.Prefix + " " : "") + written;
                }
                else
                {
                    int i = bestTown.Line;
                    string written = MostlyUpper(lines[i]) ? hit.Written.ToUpperInvariant() : hit.Written;
                    lines[i] = (hit.Prefix.Length > 0 ? hit.Prefix + " " : "") + written;
                }
            }
            if (bestStreet != null && bestStreet.Hit != null)
            {
                var hit = bestStreet.Hit;
                int i = bestStreet.Line;
                result.Street = hit.Name;
                string written = MostlyUpper(lines[i]) ? hit.Written.ToUpperInvariant() : hit.Written;
                lines[i] = (hit.Prefix.Length > 0 ? hit.Prefix + " " : "") + written;
                result.HouseNumber = HouseNumber(hit.Prefix);
            }

            lines[pcIndex] = pcPrefix.Length > 0 ? pcPrefix + " " + bestPc : bestPc;
            // Anything read after the postcode on its line (e.g. "UK") is kept.
            if (pc.LastWord + 1 < pc.Reading.Words.Count)
                lines[pcIndex] += " " + string.Join(" ", pc.Reading.Words.Skip(pc.LastWord + 1).Select(w => w.Text));

            result.Lines = lines.Where(l => l.Trim().Length > 0).ToList();
            double lineConf = block.Average(r => r.Line.Confidence);
            double found = (result.Street != null ? 0.5 : 0) + (result.Town != null ? 0.5 : 0);
            result.Confidence = Math.Min(1, 0.5 * result.PostcodeConfidence + 0.2 * lineConf + 0.3 * found);
            return result;
        }

        /// <summary>Penalty (nats) for a candidate postcode whose street or town isn't found in the writing.</summary>
        public double MissingNamePenalty = 8.0;
        /// <summary>Reward when the street read is one of the postcode's own streets.</summary>
        public double PostcodeStreetBonus = 6.0;

        private sealed class TownFit { public NameHit Hit; public int Line = -1; }
        private sealed class StreetFit { public NameHit Hit; public int Line = -1; }

        /// <summary>The lowest line (or the start of the postcode line) that matches a town of the district.</summary>
        private TownFit FitTown(List<LineReading> block, List<Folded> folded, PostcodeHit pc, int pcStart, string outward)
        {
            var fit = new TownFit();
            var towns = _db.TownsOfDistrict(outward);
            if (towns.Count == 0) return fit;
            int pcIndex = block.Count - 1;
            if (pc.FirstWord > 0)
            {
                var hit = MatchSuffix(pc.Reading, folded[pcIndex], pcStart, towns);
                if (hit != null) { fit.Hit = hit; fit.Line = pcIndex; return fit; }
            }
            for (int i = pcIndex - 1; i >= 1; i--)
            {
                var hit = MatchSuffix(block[i], folded[i], block[i].Columns, towns);
                if (hit != null) { fit.Hit = hit; fit.Line = i; return fit; }
            }
            return fit;
        }

        /// <summary>The best match among the sector's streets on the lines up to <paramref name="lastLine"/>.</summary>
        private StreetFit FitStreet(List<LineReading> block, List<Folded> folded, string postcode, int lastLine)
        {
            var fit = new StreetFit();
            var streets = _db.StreetsOfSector(postcode).Select(x => x.Name).Distinct().Take(400).ToList();
            if (streets.Count == 0) return fit;
            int first = lastLine >= 1 ? 1 : 0;   // line 0 is usually the name
            for (int i = Math.Min(lastLine, block.Count - 1); i >= first; i--)
            {
                var hit = MatchSuffix(block[i], folded[i], block[i].Columns, streets);
                if (hit != null && (fit.Hit == null || hit.Margin < fit.Hit.Margin)) { fit.Hit = hit; fit.Line = i; }
            }
            return fit;
        }

        private static string HouseNumber(string prefix)
        {
            if (string.IsNullOrEmpty(prefix)) return null;
            var tokens = prefix.Split(new[] { ' ', ',' }, StringSplitOptions.RemoveEmptyEntries);
            var last = tokens.LastOrDefault(t => t.Any(char.IsDigit));
            return last;
        }

        private static Box Union(IEnumerable<Box> boxes)
        {
            int x0 = int.MaxValue, y0 = int.MaxValue, x1 = int.MinValue, y1 = int.MinValue;
            foreach (var b in boxes)
            {
                x0 = Math.Min(x0, b.X); y0 = Math.Min(y0, b.Y);
                x1 = Math.Max(x1, b.X + b.Width); y1 = Math.Max(y1, b.Y + b.Height);
            }
            return x0 == int.MaxValue ? new Box() : new Box(x0, y0, x1 - x0, y1 - y0);
        }
    }
}
