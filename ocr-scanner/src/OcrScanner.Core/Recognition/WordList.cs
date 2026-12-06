using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace OcrScanner.Recognition
{
    /// <summary>
    /// A word list used to correct recognition mistakes. Correction uses the network's own
    /// probabilities: a dictionary word replaces the recognised word only when the ink supports
    /// it nearly as well (for example "Tuesday" for "7uesday" when '7' and 'T' were close calls).
    ///
    /// The file is plain text, one word per line (UTF-8). Lines starting with # are ignored.
    /// Capitalised entries (names) keep their capitals.
    /// </summary>
    public sealed class WordList
    {
        private readonly HashSet<string> _words = new HashSet<string>(StringComparer.Ordinal);
        private readonly Dictionary<string, string> _display = new Dictionary<string, string>(StringComparer.Ordinal);
        private readonly Dictionary<int, List<string>> _byLength = new Dictionary<int, List<string>>();

        /// <summary>Cost of a missing or extra character (in -log probability units).</summary>
        public double IndelCost = 3.0;

        /// <summary>How much worse (in -log probability) a dictionary word may fit than the raw reading,
        /// plus <see cref="TolerancePerLetter"/> for each letter.</summary>
        public double Tolerance = 1.5;
        public double TolerancePerLetter = 0.6;

        /// <summary>Words whose least certain letter is above this probability are never changed.</summary>
        public double ConfidentLetter = 0.75;

        public int Count { get { return _words.Count; } }

        public static WordList Load(params string[] paths)
        {
            var list = new WordList();
            foreach (string path in paths)
            {
                foreach (string raw in File.ReadAllLines(path))
                {
                    string w = raw.Trim();
                    if (w.Length < 2 || w.StartsWith("#", StringComparison.Ordinal)) continue;
                    if (!w.All(char.IsLetter)) continue; // skip possessives, abbreviations with dots, etc.
                    list.Add(w);
                }
            }
            return list;
        }

        public void Add(string word)
        {
            string key = word.ToLowerInvariant();
            if (_words.Add(key))
            {
                List<string> bucket;
                if (!_byLength.TryGetValue(key.Length, out bucket)) _byLength[key.Length] = bucket = new List<string>();
                bucket.Add(key);
            }
            // Remember capitalisation of proper nouns (but a lower-case entry wins).
            string existing;
            if (!_display.TryGetValue(key, out existing) || char.IsUpper(existing[0])) _display[key] = word;
        }

        /// <summary>True if the word is listed in lower case (an ordinary word, not only a name).</summary>
        public bool IsCommonLowercase(string word)
        {
            string display;
            return _display.TryGetValue(word.ToLowerInvariant(), out display) && char.IsLower(display[0]);
        }

        public bool Contains(string word)
        {
            return _words.Contains(word.ToLowerInvariant());
        }

        /// <summary>
        /// Best dictionary replacement for a recognised word, or null to keep it.
        /// </summary>
        /// <param name="current">The recognised letters.</param>
        /// <param name="probabilities">Per character: class probabilities from the network (null = certain).</param>
        /// <param name="labels">Class labels of the network outputs.</param>
        /// <param name="uncertainSegmentation">True when touching characters were cut apart, so letter
        /// confidences can't be trusted on their own.</param>
        public string Correct(string current, IList<float[]> probabilities, string labels, bool uncertainSegmentation = false)
        {
            if (current.Length < 2 || Contains(current)) return null;
            int n = current.Length;
            double weakest = uncertainSegmentation ? 0 : 1;
            foreach (var p in probabilities)
            {
                if (p == null) continue;
                float max = 0;
                foreach (float v in p) if (v > max) max = v;
                weakest = Math.Min(weakest, max);
            }
            if (weakest > ConfidentLetter) return null; // the network was sure of every letter

            // Cost of each position for each dictionary letter.
            var cost = new double[n][];
            double currentCost = 0;
            for (int i = 0; i < n; i++)
            {
                cost[i] = new double[26];
                float[] p = probabilities[i];
                for (int c = 0; c < 26; c++)
                {
                    char letter = (char)('a' + c);
                    if (p == null)
                    {
                        cost[i][c] = char.ToLowerInvariant(current[i]) == letter ? 0 : 9;
                        continue;
                    }
                    int idx = labels.IndexOf(CharacterSet.ToLabel(letter));
                    cost[i][c] = idx < 0 ? 9 : -Math.Log(Math.Max(p[idx], 1e-4));
                }
                char cur = char.ToLowerInvariant(current[i]);
                currentCost += cur >= 'a' && cur <= 'z' ? cost[i][cur - 'a'] : CostOf(probabilities[i], labels, current[i]);
            }

            string best = null;
            double bestCost = double.MaxValue;
            for (int len = Math.Max(2, n - 1); len <= n + 1; len++)
            {
                List<string> bucket;
                if (!_byLength.TryGetValue(len, out bucket)) continue;
                foreach (string w in bucket)
                {
                    double c = Align(cost, w, bestCost);
                    if (c < bestCost)
                    {
                        bestCost = c;
                        best = w;
                    }
                }
            }

            if (best == null || bestCost - currentCost > Tolerance + TolerancePerLetter * n) return null;
            return ApplyCase(current, _display[best]);
        }

        private static double CostOf(float[] p, string labels, char c)
        {
            if (p == null) return 0;
            int idx = labels.IndexOf(CharacterSet.ToLabel(c));
            return idx < 0 ? 0 : -Math.Log(Math.Max(p[idx], 1e-4));
        }

        /// <summary>Edit-distance alignment where substitutions cost -log p; stops early above <paramref name="limit"/>.</summary>
        private double Align(double[][] cost, string word, double limit)
        {
            int n = cost.Length, m = word.Length;
            var prev = new double[m + 1];
            var cur = new double[m + 1];
            for (int j = 0; j <= m; j++) prev[j] = j * IndelCost;
            for (int i = 1; i <= n; i++)
            {
                cur[0] = i * IndelCost;
                double rowMin = cur[0];
                for (int j = 1; j <= m; j++)
                {
                    int letter = word[j - 1] - 'a';
                    double sub = prev[j - 1] + (letter >= 0 && letter < 26 ? cost[i - 1][letter] : 9);
                    double del = prev[j] + IndelCost;
                    double ins = cur[j - 1] + IndelCost;
                    double v = Math.Min(sub, Math.Min(del, ins));
                    cur[j] = v;
                    if (v < rowMin) rowMin = v;
                }
                if (rowMin >= limit) return double.MaxValue;
                var t = prev; prev = cur; cur = t;
            }
            return prev[m];
        }

        private static string ApplyCase(string original, string word)
        {
            int letters = original.Count(char.IsLetter);
            int upper = original.Count(char.IsUpper);
            if (letters >= 2 && upper == letters) return word.ToUpperInvariant();
            if (char.IsUpper(word[0])) return word; // proper noun from the list
            if (char.IsUpper(original[0])) return char.ToUpperInvariant(word[0]) + word.Substring(1);
            return word;
        }
    }
}
