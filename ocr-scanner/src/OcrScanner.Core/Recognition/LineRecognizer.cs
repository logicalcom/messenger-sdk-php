using System;
using System.Collections.Generic;
using System.Linq;
using OcrScanner.Imaging;
using OcrScanner.Layout;

namespace OcrScanner.Recognition
{
    /// <summary>
    /// Recognises one text line: groups components into characters, splits touching characters,
    /// classifies them, finds word boundaries and fixes case / letter-digit confusions from context.
    /// </summary>
    public sealed class LineRecognizer
    {
        private readonly CharClassifier _classifier;

        /// <summary>Reward per character when choosing how to split touching characters.</summary>
        public double SplitBonus = 0.3;

        /// <summary>Optional word list for correcting uncertain words.</summary>
        public WordList Words;

        public LineRecognizer(CharClassifier classifier)
        {
            _classifier = classifier;
        }

        /// <summary>One recognised character with its position.</summary>
        private sealed class Unit
        {
            public char Char;
            public float Probability;
            public float[] Probabilities;   // null for marks recognised by geometry
            public int Left, Top, Right, Bottom;
            public bool JoinedToPrevious;   // produced by splitting the same blob: never a space before it
            public bool IsMark;             // . , ' - _ "
            public bool HasDotAbove;        // separate small piece above the body (i, j)
            public double Aspect { get { return (double)(Right - Left + 1) / (Bottom - Top + 1); } }
        }

        private sealed class Group
        {
            public readonly HashSet<int> Ids = new HashSet<int>();
            public int Left = int.MaxValue, Top = int.MaxValue, Right = -1, Bottom = -1;

            public void Add(Component c)
            {
                Ids.Add(c.Id);
                Left = Math.Min(Left, c.Left);
                Top = Math.Min(Top, c.Top);
                Right = Math.Max(Right, c.Right);
                Bottom = Math.Max(Bottom, c.Bottom);
            }

            public void Absorb(Group g)
            {
                foreach (int id in g.Ids) Ids.Add(id);
                Left = Math.Min(Left, g.Left);
                Top = Math.Min(Top, g.Top);
                Right = Math.Max(Right, g.Right);
                Bottom = Math.Max(Bottom, g.Bottom);
            }

            public int Width { get { return Right - Left + 1; } }
            public int Height { get { return Bottom - Top + 1; } }
            public bool HasDotAbove;
        }

        public OcrLine Recognize(TextLine line, ComponentMap map)
        {
            double h = line.CharHeight;
            List<Group> groups = BuildGroups(line, h);
            if (groups.Count == 0) return null;

            // Baseline: straight line through the bottoms of full-size characters (robust fit).
            double slope, intercept;
            FitBaseline(groups, h, out slope, out intercept);
            Func<double, double> baseline = x => intercept + slope * x;

            // Cap height: tall characters (capitals, digits, ascenders) set the scale for punctuation.
            var heights = groups.Select(g => (double)g.Height).OrderBy(v => v).ToList();
            double capH = Math.Max(h, heights[(int)Math.Min(heights.Count - 1, heights.Count * 0.8)]);

            var units = new List<Unit>();
            foreach (var g in groups)
            {
                double bl = baseline((g.Left + g.Right) / 2.0);
                Unit mark;
                if (TryMark(g, capH, bl, out mark))
                {
                    if (mark != null) units.Add(mark);
                    continue;
                }
                var classified = ClassifyGroup(g, map, h);
                if (g.HasDotAbove && classified.Count == 1) classified[0].HasDotAbove = true;
                units.AddRange(classified);
            }
            units = MergeQuotes(units, h);
            if (units.Count == 0) return null;

            // Word boundaries.
            double spaceGap = SpaceThreshold(units, h);
            var words = new List<List<Unit>>();
            var current = new List<Unit>();
            for (int i = 0; i < units.Count; i++)
            {
                if (i > 0 && !units[i].JoinedToPrevious && units[i].Left - units[i - 1].Right - 1 > spaceGap)
                {
                    words.Add(current);
                    current = new List<Unit>();
                }
                current.Add(units[i]);
            }
            words.Add(current);

            var caseInfo = LineCaseInfo.Measure(units, baseline, h);
            var result = new OcrLine();
            bool sentenceStart = true;
            foreach (var w in words)
            {
                FixWord(w, caseInfo, baseline, h, sentenceStart);
                string text = WordText(w, sentenceStart, result.Words.Count == 0);
                if (text == null) continue;
                result.Words.Add(new OcrWord
                {
                    Text = text,
                    Confidence = w.Average(u => (double)u.Probability),
                    Box = BoxOf(w)
                });
                char last = text[text.Length - 1];
                sentenceStart = last == '.' || last == '!' || last == '?';
            }
            if (result.Words.Count == 0) return null;
            result.Box = BoxOf(units);
            return result;
        }

        // ------------------------------------------------------------------ grouping

        private static List<Group> BuildGroups(TextLine line, double h)
        {
            var groups = new List<Group>();
            foreach (var c in line.Components.OrderBy(c => c.Left))
            {
                var g = new Group();
                g.Add(c);
                groups.Add(g);
            }

            // Merge pieces that sit above/below each other: i j ! ? : ; = % accents, broken strokes.
            bool changed = true;
            while (changed)
            {
                changed = false;
                for (int i = 0; i < groups.Count && !changed; i++)
                {
                    for (int j = i + 1; j < groups.Count && !changed; j++)
                    {
                        var a = groups[i];
                        var b = groups[j];
                        if (b.Left > a.Right + 2) continue;
                        int overlap = Math.Min(a.Right, b.Right) - Math.Max(a.Left, b.Left) + 1;
                        int narrow = Math.Min(a.Width, b.Width);
                        bool stacked = overlap >= narrow * 0.5;
                        // Don't join two full-height characters that merely overlap (italic / sloppy writing),
                        // unless one is mostly inside the other.
                        bool bothTall = a.Height > h * 0.6 && b.Height > h * 0.6;
                        int vOverlap = Math.Min(a.Bottom, b.Bottom) - Math.Max(a.Top, b.Top);
                        if (bothTall && vOverlap > 0 && overlap < narrow * 0.8) stacked = false;
                        if (stacked && a.Width + b.Width - overlap > h * 1.6) stacked = false; // would be too wide
                        if (stacked)
                        {
                            var upper = a.Bottom < b.Top ? a : b.Bottom < a.Top ? b : null;
                            var lower = upper == a ? b : a;
                            if (upper != null && upper.Height < lower.Height * 0.5 && upper.Width < h * 0.6) a.HasDotAbove = true;
                            else if (b.HasDotAbove) a.HasDotAbove = true;
                            a.Absorb(b);
                            groups.RemoveAt(j);
                            changed = true;
                        }
                    }
                }
            }
            return groups.OrderBy(g => g.Left).ToList();
        }

        private static void FitBaseline(List<Group> groups, double h, out double slope, out double intercept)
        {
            var pts = groups.Where(g => g.Height >= h * 0.6).Select(g => new[] { (g.Left + g.Right) / 2.0, (double)g.Bottom }).ToList();
            if (pts.Count == 0) pts = groups.Select(g => new[] { (g.Left + g.Right) / 2.0, (double)g.Bottom }).ToList();
            slope = 0;
            intercept = LineFinder.Median(pts.Select(p => p[1]).ToList());
            if (pts.Count < 3) return;

            for (int round = 0; round < 2; round++)
            {
                double n = pts.Count, sx = 0, sy = 0, sxx = 0, sxy = 0;
                foreach (var p in pts)
                {
                    sx += p[0]; sy += p[1]; sxx += p[0] * p[0]; sxy += p[0] * p[1];
                }
                double den = n * sxx - sx * sx;
                if (Math.Abs(den) < 1e-9) return;
                double s = (n * sxy - sx * sy) / den;
                double c = (sy - s * sx) / n;
                if (Math.Abs(s) > 0.2) return; // implausible slope; keep the flat median
                slope = s;
                intercept = c;
                // Drop descenders (points well below the line) and refit.
                double sl = slope, ic = intercept;
                var kept = pts.Where(p => p[1] - (ic + sl * p[0]) < h * 0.15).ToList();
                if (kept.Count < 3 || kept.Count == pts.Count) return;
                pts = kept;
            }
        }

        // ------------------------------------------------------------------ punctuation by geometry

        /// <summary>
        /// Small marks are recognised from size and position, which the network cannot see because
        /// every character is scaled to the same size. Returns false for normal characters.
        /// mark == null means "noise, drop it".
        /// </summary>
        private static bool TryMark(Group g, double h, double baseline, out Unit mark)
        {
            // h here is the cap height of the line.
            mark = null;
            bool small = g.Height < h * 0.42 && g.Width < h * 0.6;
            bool flat = g.Height < h * 0.25 && g.Width > g.Height * 1.5 && g.Width < h * 1.5;
            if (!small && !flat) return false;

            double topAbove = baseline - g.Top;       // how high the top is above the baseline
            double bottomAbove = baseline - g.Bottom; // > 0: bottom sits above the baseline
            char c;
            if (flat && g.Width > g.Height * 1.5)
            {
                c = topAbove < h * 0.2 ? '_' : '-';
            }
            else if (bottomAbove > h * 0.45)
            {
                c = '\''; // high mark: apostrophe / quote
            }
            else if (topAbove < h * 0.45)
            {
                bool tall = g.Height > g.Width * 1.3;
                c = tall && g.Bottom > baseline + h * 0.05 ? ',' : '.';
            }
            else
            {
                // Mid-height speck that is not a hyphen: classify normally if it has some size, else ignore.
                if (g.Height >= h * 0.3) return false;
                return true;
            }

            mark = new Unit
            {
                Char = c, Probability = 0.9f, IsMark = true,
                Left = g.Left, Top = g.Top, Right = g.Right, Bottom = g.Bottom
            };
            return true;
        }

        /// <summary>Two apostrophes side by side become a double quote.</summary>
        private static List<Unit> MergeQuotes(List<Unit> units, double h)
        {
            var result = new List<Unit>();
            foreach (var u in units)
            {
                var prev = result.Count > 0 ? result[result.Count - 1] : null;
                if (prev != null && prev.Char == '\'' && u.Char == '\'' && u.Left - prev.Right < h * 0.35)
                {
                    prev.Char = '"';
                    prev.Right = u.Right;
                    prev.Top = Math.Min(prev.Top, u.Top);
                    prev.Bottom = Math.Max(prev.Bottom, u.Bottom);
                    continue;
                }
                result.Add(u);
            }
            return result;
        }

        // ------------------------------------------------------------------ classification and splitting

        private List<Unit> ClassifyGroup(Group g, ComponentMap map, double h)
        {
            int w = g.Width, ht = g.Height;
            float[] ink = map.ExtractInk(g.Ids, g.Left, g.Top, w, ht);
            CharGuess whole = _classifier.Classify(ink, w, ht);

            // Split only when the blob is too wide for one character or the network is unsure of it.
            bool veryWide = w > h * 1.7;
            bool unsure = w > h * 0.8 && whole.Probability < 0.8;
            if (!veryWide && !unsure)
            {
                return new List<Unit> { ToUnit(whole, g.Left, g.Top, g.Right, g.Bottom, false) };
            }

            var split = SplitTouching(ink, w, ht, g.Left, g.Top, h, whole, veryWide);
            return split ?? new List<Unit> { ToUnit(whole, g.Left, g.Top, g.Right, g.Bottom, false) };
        }

        /// <summary>
        /// Tries cut positions at thin points of the blob and keeps the combination of pieces the
        /// network is most confident about (dynamic programming). Returns null to keep it whole.
        /// </summary>
        private List<Unit> SplitTouching(float[] ink, int w, int ht, int left, int top, double h, CharGuess whole, bool veryWide)
        {
            var profile = new int[w];
            for (int x = 0; x < w; x++)
                for (int y = 0; y < ht; y++)
                    if (ink[y * w + x] > 0) profile[x]++;

            int minSeg = Math.Max(2, (int)(h * 0.22));
            var candidates = new List<int>();
            for (int x = minSeg; x <= w - minSeg; x++)
            {
                int p = profile[x];
                bool localMin = (x == 0 || p <= profile[x - 1]) && (x == w - 1 || p <= profile[x + 1]);
                if (localMin && p <= Math.Max(2, ht * 0.25)) candidates.Add(x);
            }
            // Keep the thinnest cut within each neighbourhood.
            var cuts = new List<int>();
            foreach (int x in candidates.OrderBy(x => profile[x]).ThenBy(x => x))
            {
                if (cuts.All(c => Math.Abs(c - x) >= minSeg)) cuts.Add(x);
                if (cuts.Count >= 12) break;
            }
            if (cuts.Count == 0) return null;
            cuts.Sort();

            var points = new List<int> { 0 };
            points.AddRange(cuts);
            points.Add(w);
            int n = points.Count;

            var best = new double[n];
            var from = new int[n];
            var guess = new CharGuess[n, n];
            for (int j = 1; j < n; j++) best[j] = double.NegativeInfinity;
            best[0] = 0;

            for (int j = 1; j < n; j++)
            {
                for (int i = Math.Max(0, j - 4); i < j; i++)
                {
                    if (double.IsNegativeInfinity(best[i])) continue;
                    int segW = points[j] - points[i];
                    if (segW < h * 0.22 || segW > h * 1.4) continue;
                    CharGuess cg = ClassifySlice(ink, w, ht, points[i], points[j]);
                    if (cg == null) continue;
                    guess[i, j] = cg;
                    double score = best[i] + Math.Log(Math.Max(cg.Probability, 1e-4)) + SplitBonus;
                    if (score > best[j])
                    {
                        best[j] = score;
                        from[j] = i;
                    }
                }
            }

            if (double.IsNegativeInfinity(best[n - 1])) return null;

            var pieces = new List<int[]>();
            for (int j = n - 1; j > 0; j = from[j]) pieces.Add(new[] { from[j], j });
            pieces.Reverse();
            if (pieces.Count < 2) return null;

            // Keep the split only if the pieces are clearly more convincing than the whole blob.
            double meanPiece = pieces.Average(pc => (double)guess[pc[0], pc[1]].Probability);
            double minPiece = pieces.Min(pc => (double)guess[pc[0], pc[1]].Probability);
            bool allAlnum = pieces.All(pc => char.IsLetterOrDigit(guess[pc[0], pc[1]].Label));
            if (!allAlnum) return null; // fragments of one letter often look like brackets or slashes
            if (!veryWide && (meanPiece < whole.Probability + 0.2 || minPiece < 0.5)) return null;

            var units = new List<Unit>();
            foreach (var pc in pieces)
            {
                int x0 = points[pc[0]], x1 = points[pc[1]];
                int y0, y1;
                InkRows(ink, w, ht, x0, x1, out y0, out y1);
                var u = ToUnit(guess[pc[0], pc[1]], left + x0, top + y0, left + x1 - 1, top + y1, units.Count > 0);
                units.Add(u);
            }
            return units;
        }

        private CharGuess ClassifySlice(float[] ink, int w, int ht, int x0, int x1)
        {
            int y0, y1;
            if (!InkRows(ink, w, ht, x0, x1, out y0, out y1)) return null;
            int sw = x1 - x0, sh = y1 - y0 + 1;
            var slice = new float[sw * sh];
            int count = 0;
            for (int y = 0; y < sh; y++)
                for (int x = 0; x < sw; x++)
                {
                    float v = ink[(y + y0) * w + x + x0];
                    slice[y * sw + x] = v;
                    if (v > 0) count++;
                }
            if (count < 4) return null;
            return _classifier.Classify(slice, sw, sh);
        }

        private static bool InkRows(float[] ink, int w, int ht, int x0, int x1, out int y0, out int y1)
        {
            y0 = -1;
            y1 = -1;
            for (int y = 0; y < ht; y++)
            {
                for (int x = x0; x < x1; x++)
                {
                    if (ink[y * w + x] > 0)
                    {
                        if (y0 < 0) y0 = y;
                        y1 = y;
                        break;
                    }
                }
            }
            if (y0 < 0)
            {
                y0 = 0;
                y1 = ht - 1;
                return false;
            }
            return true;
        }

        private static Unit ToUnit(CharGuess g, int l, int t, int r, int b, bool joined)
        {
            return new Unit
            {
                Char = g.Label, Probability = g.Probability, Probabilities = g.Probabilities,
                Left = l, Top = t, Right = r, Bottom = b, JoinedToPrevious = joined
            };
        }

        // ------------------------------------------------------------------ words

        private static double SpaceThreshold(List<Unit> units, double h)
        {
            var gaps = new List<double>();
            for (int i = 1; i < units.Count; i++)
            {
                if (units[i].JoinedToPrevious) continue;
                gaps.Add(Math.Max(0, units[i].Left - units[i - 1].Right - 1));
            }
            if (gaps.Count == 0) return double.MaxValue;

            // Two-means clustering of gap sizes: letter gaps vs word gaps.
            double lo = gaps.Min(), hi = gaps.Max();
            if (hi - lo < h * 0.2) return hi >= h * 0.45 ? lo - 1 : h * 0.45; // all gaps alike
            for (int it = 0; it < 20; it++)
            {
                double mid = (lo + hi) / 2;
                var a = gaps.Where(g => g <= mid).ToList();
                var b = gaps.Where(g => g > mid).ToList();
                if (a.Count == 0 || b.Count == 0) break;
                lo = a.Average();
                hi = b.Average();
            }
            double threshold = (lo + hi) / 2;
            return Math.Max(h * 0.2, Math.Min(h * 0.9, threshold));
        }

        // ------------------------------------------------------------------ context fixes

        /// <summary>Line-wide measurements used to tell upper from lower case.</summary>
        private sealed class LineCaseInfo
        {
            public double LowerThreshold; // a letter whose top is below this height above the baseline is lower case
            public double DescenderDepth;

            public static LineCaseInfo Measure(List<Unit> units, Func<double, double> baseline, double h)
            {
                var xh = new List<double>();
                var cap = new List<double>();
                var all = new List<double>();
                foreach (var u in units)
                {
                    if (u.IsMark || u.Probabilities == null) continue;
                    double above = baseline((u.Left + u.Right) / 2.0) - u.Top;
                    all.Add(above);
                    if (u.Probability < 0.6) continue;
                    if ("aenr".IndexOf(u.Char) >= 0) xh.Add(above);
                    else if ("ABDEFGHNQRTbdfh0123456789".IndexOf(u.Char) >= 0) cap.Add(above);
                }
                double threshold;
                if (xh.Count > 0 && cap.Count > 0) threshold = (LineFinder.Median(xh) + LineFinder.Median(cap)) / 2;
                else if (cap.Count > 0) threshold = LineFinder.Median(cap) * 0.78;
                else if (xh.Count > 0) threshold = LineFinder.Median(xh) * 1.3;
                else
                {
                    all.Sort();
                    double tall = all.Count == 0 ? h : all[(int)Math.Min(all.Count - 1, all.Count * 0.9)];
                    threshold = tall * 0.75;
                }
                return new LineCaseInfo { LowerThreshold = threshold, DescenderDepth = h * 0.18 };
            }
        }

        // Shapes that are easily confused between digits and letters.
        private static readonly Dictionary<char, char> LetterToDigit = new Dictionary<char, char>
        {
            { 'O', '0' }, { 'o', '0' }, { 'D', '0' }, { 'Q', '0' }, { 'I', '1' }, { 'l', '1' }, { 'i', '1' }, { 'L', '1' }, { 'S', '5' }, { 's', '5' },
            { 'Z', '2' }, { 'z', '2' }, { 'B', '8' }, { 'G', '6' }, { 'b', '6' }, { 'g', '9' }, { 'q', '9' }, { 'T', '7' }, { 'A', '4' }
        };
        private static readonly Dictionary<char, char> DigitToLetter = new Dictionary<char, char>
        {
            { '0', 'O' }, { '1', 'l' }, { '5', 'S' }, { '2', 'Z' }, { '8', 'B' }, { '6', 'b' }, { '9', 'g' }, { '4', 'A' }, { '7', 'T' }
        };

        private void FixWord(List<Unit> word, LineCaseInfo info, Func<double, double> baseline, double h, bool sentenceStart)
        {
            var classified = word.Where(u => u.Probabilities != null).ToList();
            if (classified.Count == 0) return;
            string labels = _classifier.Labels;

            // 1. A dotted stem is i or j.
            foreach (var u in classified)
            {
                if (!u.HasDotAbove) continue;
                char up = char.ToUpperInvariant(u.Char);
                if (up == 'I' || up == 'L' || u.Char == '1' || u.Char == '!' || u.Char == '7') u.Char = 'i';
                else if (up == 'J') u.Char = 'j';
            }

            int digits = classified.Count(u => char.IsDigit(u.Char) && u.Probability > 0.5);
            int letters = classified.Count(u => char.IsLetter(u.Char) && u.Probability > 0.5);

            // 2. Letters inside numbers and digits inside words.
            if (digits > letters)
            {
                foreach (var u in classified.Where(u => !char.IsDigit(u.Char)))
                {
                    char d;
                    if (!u.HasDotAbove && LetterToDigit.TryGetValue(u.Char, out d)) Switch(u, labels, d);
                    else SwitchIfPlausible(u, labels, char.IsDigit);
                }
            }
            else if (letters >= 1 && letters >= digits)
            {
                foreach (var u in classified.Where(u => char.IsDigit(u.Char)))
                {
                    char l;
                    if (DigitToLetter.TryGetValue(u.Char, out l)) Switch(u, labels, l);
                    else SwitchIfPlausible(u, labels, char.IsLetter);
                }
            }
            // Symbols in the middle of a word ("Tue(day") are usually misread letters.
            if (letters >= 2)
            {
                for (int k = 0; k < word.Count; k++)
                {
                    var u = word[k];
                    if (u.Probabilities == null || char.IsLetterOrDigit(u.Char)) continue;
                    bool inside = k > 0 && k < word.Count - 1 && char.IsLetter(word[k - 1].Char) && char.IsLetter(word[k + 1].Char);
                    if (inside || "*()[]/".IndexOf(u.Char) >= 0) SwitchIfPlausible(u, labels, char.IsLetter, 0.02f);
                }
            }

            // 3. Upper / lower case for letters that look the same in both cases.
            foreach (var u in classified)
            {
                if (!CharacterSet.IsCaseMerged(u.Char)) continue;
                double mid = (u.Left + u.Right) / 2.0;
                double bl = baseline(mid);
                double above = bl - u.Top;
                bool descends = u.Bottom - bl > info.DescenderDepth;
                bool lower;
                if (u.Char == 'J' || u.Char == 'P' || u.Char == 'Y') lower = descends || above < info.LowerThreshold;
                else lower = above < info.LowerThreshold;
                u.Char = lower ? char.ToLowerInvariant(u.Char) : u.Char;
            }

            // 4. Word-level case consistency: "hELLo" -> "hello", "skiLLs" -> "skills", "HeLLO" -> "HELLO".
            //    Only letters whose shape or height really differs between cases count as evidence:
            //    k and l are tall in both cases, so they follow the rest of the word.
            var letterUnits = classified.Where(u => char.IsLetter(u.Char)).ToList();
            if (letterUnits.Count >= 2)
            {
                var rest = letterUnits.Skip(1).ToList();
                int lowerEvidence = rest.Count(u => char.IsLower(u.Char) && (u.HasDotAbove || !CaseAmbiguous(u.Char)));
                int upperEvidence = rest.Count(u => char.IsUpper(u.Char) && !CaseAmbiguous(u.Char));
                bool distinctLower = rest.Any(u => CharacterSet.DistinctLower.IndexOf(u.Char) >= 0);
                if (lowerEvidence > upperEvidence || (lowerEvidence == upperEvidence && distinctLower))
                {
                    foreach (var u in rest.Where(u => CharacterSet.IsCaseMerged(char.ToUpperInvariant(u.Char)) || lowerEvidence >= 3 * Math.Max(1, upperEvidence)))
                        u.Char = char.ToLowerInvariant(u.Char);
                }
                else if (upperEvidence > lowerEvidence)
                {
                    foreach (var u in letterUnits.Where(u => CharacterSet.IsCaseMerged(char.ToUpperInvariant(u.Char)) || upperEvidence >= 3 * Math.Max(1, lowerEvidence)))
                        u.Char = char.ToUpperInvariant(u.Char);
                }
            }

            // 5. A thin plain stroke in the L/I/1 family is decided from height and context.
            for (int k = 0; k < classified.Count; k++)
            {
                var u = classified[k];
                char up = char.ToUpperInvariant(u.Char);
                if (u.HasDotAbove || (up != 'L' && up != 'I' && u.Char != '1')) continue;
                double above = baseline((u.Left + u.Right) / 2.0) - u.Top;
                bool xHeightOnly = above < info.LowerThreshold && u.Bottom - baseline((u.Left + u.Right) / 2.0) < info.DescenderDepth;
                if (digits > letters)
                {
                    if (u.Aspect <= 0.42) u.Char = '1';
                }
                else if (xHeightOnly && letterUnits.Count > 1 && u.Aspect < 0.6)
                {
                    u.Char = 'i'; // only x-height tall: an i whose dot merged into a neighbour (e.g. "fi")
                }
                else if (u.Aspect <= 0.42)
                {
                    bool upperWord = letterUnits.Count > 1 && letterUnits.Where(x => x != u).All(x => !char.IsLower(x.Char));
                    bool capitalPosition = k == 0 && sentenceStart;
                    u.Char = upperWord || capitalPosition ? 'I' : 'l';
                }
            }
            // A lone "l" between spaces is far more likely to be "I" (the pronoun).
            if (word.Count == 1 && word[0].Char == 'l' && word[0].Probabilities != null) word[0].Char = 'I';
        }

        /// <summary>Builds the word's text, removing ruled-line remnants and applying the word list.</summary>
        private string WordText(List<Unit> word, bool sentenceStart, bool lineStart)
        {
            // Underscores at the ends of a word are almost always leftovers of ruled lines or underlines.
            int start = 0, end = word.Count;
            while (start < end && word[start].Char == '_') start++;
            while (end > start && word[end - 1].Char == '_') end--;
            if (start >= end) return null;
            var units = word.GetRange(start, end - start);

            // Leading/trailing punctuation is kept aside; the core is checked against the word list.
            int cs = 0, ce = units.Count;
            while (cs < ce && !char.IsLetterOrDigit(units[cs].Char)) cs++;
            while (ce > cs && !char.IsLetterOrDigit(units[ce - 1].Char)) ce--;
            string prefix = new string(units.Take(cs).Select(u => u.Char).ToArray());
            string suffix = new string(units.Skip(ce).Select(u => u.Char).ToArray());
            var core = units.GetRange(cs, ce - cs);
            string coreText = new string(core.Select(u => u.Char).ToArray());

            if (Words != null && core.Count >= 2 && core.All(u => char.IsLetterOrDigit(u.Char)))
            {
                int letters = core.Count(u => char.IsLetter(u.Char));
                if (letters >= 1 && letters >= core.Count - letters)
                {
                    string fixedWord = Words.Correct(coreText, core.Select(u => u.Probabilities).ToList(), _classifier.Labels,
                                                    core.Any(u => u.JoinedToPrevious));
                    if (fixedWord != null) coreText = fixedWord;

                    // Typeset "fi" ligatures have no dot on the i, so they read as "fl".
                    if (!Words.Contains(coreText) && coreText.IndexOf("fl", StringComparison.Ordinal) >= 0)
                    {
                        string fi = coreText.Replace("fl", "fi");
                        if (Words.Contains(fi)) coreText = fi;
                    }
                }
                // "Kindest" mid-sentence: k/K look alike, so prefer the ordinary lower-case word if it exists.
                if (!(sentenceStart && !lineStart) && coreText.Length > 1 && CaseAmbiguous(coreText[0]) && char.IsUpper(coreText[0]) &&
                    coreText.Skip(1).All(char.IsLower) && Words.IsCommonLowercase(coreText))
                {
                    coreText = char.ToLowerInvariant(coreText[0]) + coreText.Substring(1);
                }
            }
            return prefix + coreText + suffix;
        }

        private static void Switch(Unit u, string labels, char target)
        {
            int idx = labels.IndexOf(CharacterSet.ToLabel(target));
            if (idx < 0) return;
            u.Char = target;
            u.Probability = Math.Max(u.Probabilities[idx], 0.5f * u.Probability);
        }

        /// <summary>Letters whose two cases have the same height (k/K, l/L), so height can't decide.</summary>
        private static bool CaseAmbiguous(char c)
        {
            char up = char.ToUpperInvariant(c);
            return up == 'K' || up == 'L';
        }

        private static void SwitchIfPlausible(Unit u, string labels, Func<char, bool> wanted, float ratio = 0.15f)
        {
            int bestIdx = -1;
            for (int k = 0; k < labels.Length; k++)
            {
                if (!wanted(labels[k])) continue;
                if (bestIdx < 0 || u.Probabilities[k] > u.Probabilities[bestIdx]) bestIdx = k;
            }
            if (bestIdx >= 0 && u.Probabilities[bestIdx] >= u.Probability * ratio)
            {
                u.Char = labels[bestIdx];
                u.Probability = u.Probabilities[bestIdx];
            }
        }

        private static Box BoxOf(IEnumerable<Unit> units)
        {
            var list = units.ToList();
            int l = list.Min(u => u.Left), t = list.Min(u => u.Top), r = list.Max(u => u.Right), b = list.Max(u => u.Bottom);
            return new Box(l, t, r - l + 1, b - t + 1);
        }
    }
}
