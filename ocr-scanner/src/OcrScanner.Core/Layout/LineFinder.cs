using System;
using System.Collections.Generic;
using System.Linq;
using OcrScanner.Imaging;

namespace OcrScanner.Layout
{
    /// <summary>A line of text: its components ordered left to right.</summary>
    public sealed class TextLine
    {
        public List<Component> Components = new List<Component>();
        /// <summary>Typical character height on this line (pixels).</summary>
        public double CharHeight;

        public int Left { get { return Components.Min(c => c.Left); } }
        public int Right { get { return Components.Max(c => c.Right); } }
        public int Top { get { return Components.Min(c => c.Top); } }
        public int Bottom { get { return Components.Max(c => c.Bottom); } }
    }

    /// <summary>
    /// Groups connected components into text lines. Works left to right, following each line as
    /// it drifts up or down, so slanted or wavy handwritten lines are kept together.
    /// </summary>
    public static class LineFinder
    {
        public static List<TextLine> Find(ComponentMap map, out double typicalHeight)
        {
            var all = map.Components;
            typicalHeight = EstimateCharHeight(all);
            double h = typicalHeight;
            if (h <= 0) return new List<TextLine>();

            double noiseArea = Math.Max(3, 0.006 * h * h);
            var main = new List<Component>();
            var small = new List<Component>();
            foreach (var c in all)
            {
                if (c.Height > h * 8 || c.Width > h * 30) continue;       // pictures, frames, big graphics
                if (c.Area < noiseArea && c.Height < h * 0.3) continue;   // specks
                // Very sparse big boxes are drawings (e.g. a box or circle), not characters.
                if (c.Height > h * 3 && c.Area < 0.03 * c.Width * c.Height) continue;
                if (c.Height >= h * 0.45 || c.Width >= h * 1.2) main.Add(c);
                else small.Add(c);
            }

            var lines = new List<Building>();
            foreach (var c in main.OrderBy(c => c.Left))
            {
                Building best = null;
                double bestScore = 0;
                foreach (var line in lines)
                {
                    double lh = line.Height();
                    if (c.Left - line.Right > lh * 5) continue; // too far right of the line's end
                    double bandTop, bandBottom;
                    line.Band(out bandTop, out bandBottom);
                    double overlap = Math.Min(bandBottom, c.Bottom) - Math.Max(bandTop, c.Top);
                    if (overlap <= 0) continue;
                    double ratio = overlap / Math.Min(bandBottom - bandTop + 1, c.Height);
                    // Penalise big jumps in centre height relative to the line's current centre.
                    double centreShift = Math.Abs((bandTop + bandBottom) / 2 - c.CenterY) / Math.Max(lh, c.Height);
                    double score = ratio - centreShift * 0.5;
                    if (ratio > 0.45 && score > bestScore)
                    {
                        bestScore = score;
                        best = line;
                    }
                }
                if (best == null)
                {
                    best = new Building();
                    lines.Add(best);
                }
                best.Add(c);
            }

            MergeFragments(lines);

            // Attach dots, commas, accents and other small marks to the nearest line.
            foreach (var s in small)
            {
                Building target = null;
                double bestDist = double.MaxValue;
                foreach (var line in lines)
                {
                    double lh = line.Height();
                    if (s.CenterX < line.Left - lh || s.CenterX > line.Right + lh) continue;
                    double top, bottom;
                    line.BandNear(s.CenterX, out top, out bottom);
                    if (s.CenterY < top - lh * 0.9 || s.CenterY > bottom + lh * 0.6) continue;
                    double dist = s.CenterY < top ? top - s.CenterY : s.CenterY > bottom ? s.CenterY - bottom : 0;
                    if (dist < bestDist)
                    {
                        bestDist = dist;
                        target = line;
                    }
                }
                if (target != null) target.Comps.Add(s);
            }

            var result = new List<TextLine>();
            foreach (var b in lines)
            {
                var tl = new TextLine { Components = b.Comps.OrderBy(c => c.Left).ToList() };
                tl.CharHeight = Median(b.Comps.Where(c => c.Height >= h * 0.45).Select(c => (double)c.Height).ToList());
                if (tl.CharHeight <= 0) continue;
                result.Add(tl);
            }

            return SortReadingOrder(result);
        }

        /// <summary>Median height of plausible character components.</summary>
        public static double EstimateCharHeight(List<Component> comps)
        {
            var heights = comps.Where(c => c.Height >= 6 && c.Area >= 12 && c.Width < c.Height * 6)
                               .Select(c => (double)c.Height).ToList();
            if (heights.Count == 0) heights = comps.Where(c => c.Height >= 3).Select(c => (double)c.Height).ToList();
            if (heights.Count == 0) return 0;
            // Ignore the smallest third (punctuation, noise) before taking the median.
            heights.Sort();
            var upper = heights.Skip(heights.Count / 3).ToList();
            return Median(upper);
        }

        private static void MergeFragments(List<Building> lines)
        {
            bool merged = true;
            while (merged)
            {
                merged = false;
                for (int i = 0; i < lines.Count && !merged; i++)
                {
                    for (int j = 0; j < lines.Count && !merged; j++)
                    {
                        if (i == j) continue;
                        var a = lines[i];
                        var b = lines[j];
                        if (b.Left < a.Right) continue; // b must start after a ends
                        double lh = Math.Max(a.Height(), b.Height());
                        if (b.Left - a.Right > lh * 5) continue;
                        double at, ab, bt, bb;
                        a.BandNear(a.Right, out at, out ab);
                        b.BandNear(b.Left, out bt, out bb);
                        double overlap = Math.Min(ab, bb) - Math.Max(at, bt);
                        if (overlap > 0.5 * Math.Min(ab - at, bb - bt))
                        {
                            a.Comps.AddRange(b.Comps);
                            lines.RemoveAt(j);
                            merged = true;
                        }
                    }
                }
            }
        }

        /// <summary>Top-to-bottom; lines side by side (columns, form fields) left to right.</summary>
        private static List<TextLine> SortReadingOrder(List<TextLine> lines)
        {
            var sorted = lines.OrderBy(l => (l.Top + l.Bottom) / 2.0).ToList();
            var result = new List<TextLine>();
            while (sorted.Count > 0)
            {
                var first = sorted[0];
                double mid = (first.Top + first.Bottom) / 2.0;
                var row = sorted.Where(l => Math.Abs((l.Top + l.Bottom) / 2.0 - mid) < first.CharHeight * 0.5).OrderBy(l => l.Left).ToList();
                foreach (var l in row) sorted.Remove(l);
                result.AddRange(row);
            }
            return result;
        }

        public static double Median(List<double> values)
        {
            if (values.Count == 0) return 0;
            var s = values.OrderBy(v => v).ToList();
            int n = s.Count;
            return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
        }

        private sealed class Building
        {
            public readonly List<Component> Comps = new List<Component>();
            public int Right = int.MinValue;
            public int Left = int.MaxValue;

            public void Add(Component c)
            {
                Comps.Add(c);
                if (c.Right > Right) Right = c.Right;
                if (c.Left < Left) Left = c.Left;
            }

            public double Height()
            {
                return Median(Comps.Select(c => (double)c.Height).ToList());
            }

            /// <summary>Vertical band of the most recent components (the line's right end).</summary>
            public void Band(out double top, out double bottom)
            {
                var recent = Comps.Skip(Math.Max(0, Comps.Count - 5)).ToList();
                top = Median(recent.Select(c => (double)c.Top).ToList());
                bottom = Median(recent.Select(c => (double)c.Bottom).ToList());
                if (bottom - top < 2) bottom = top + 2;
            }

            /// <summary>Vertical band of the components nearest a given x.</summary>
            public void BandNear(double x, out double top, out double bottom)
            {
                double half = Height() * 0.5;
                var near = Comps.Where(c => c.Height >= half).OrderBy(c => Math.Abs(c.CenterX - x)).Take(5).ToList();
                if (near.Count == 0) near = Comps.OrderBy(c => Math.Abs(c.CenterX - x)).Take(5).ToList();
                top = Median(near.Select(c => (double)c.Top).ToList());
                bottom = Median(near.Select(c => (double)c.Bottom).ToList());
                if (bottom - top < 2) bottom = top + 2;
            }
        }
    }
}
