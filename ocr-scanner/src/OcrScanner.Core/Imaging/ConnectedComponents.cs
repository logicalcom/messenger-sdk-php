using System;
using System.Collections.Generic;

namespace OcrScanner.Imaging
{
    /// <summary>A blob of touching ink pixels.</summary>
    public sealed class Component
    {
        public int Id;
        public int Left, Top, Right, Bottom; // inclusive
        public int Area;                     // ink pixel count

        public int Width { get { return Right - Left + 1; } }
        public int Height { get { return Bottom - Top + 1; } }
        public double CenterX { get { return (Left + Right) / 2.0; } }
        public double CenterY { get { return (Top + Bottom) / 2.0; } }
    }

    /// <summary>8-connected component labelling (two-pass with union-find).</summary>
    public sealed class ComponentMap
    {
        public readonly int Width;
        public readonly int Height;
        /// <summary>Per-pixel component id (0 = background).</summary>
        public readonly int[] Labels;
        public readonly List<Component> Components;

        private ComponentMap(int width, int height, int[] labels, List<Component> components)
        {
            Width = width;
            Height = height;
            Labels = labels;
            Components = components;
        }

        public static ComponentMap Build(byte[] mask, int width, int height)
        {
            var labels = new int[width * height];
            var parent = new List<int> { 0 };

            for (int y = 0; y < height; y++)
            {
                int row = y * width;
                for (int x = 0; x < width; x++)
                {
                    if (mask[row + x] == 0) continue;
                    int best = 0;
                    // Previously visited neighbours: W, NW, N, NE.
                    int w = x > 0 ? labels[row + x - 1] : 0;
                    int nw = x > 0 && y > 0 ? labels[row - width + x - 1] : 0;
                    int n = y > 0 ? labels[row - width + x] : 0;
                    int ne = x < width - 1 && y > 0 ? labels[row - width + x + 1] : 0;

                    Merge(parent, ref best, w);
                    Merge(parent, ref best, nw);
                    Merge(parent, ref best, n);
                    Merge(parent, ref best, ne);
                    if (best == 0)
                    {
                        best = parent.Count;
                        parent.Add(best);
                    }
                    labels[row + x] = best;
                }
            }

            // Flatten labels to consecutive ids and gather statistics.
            var remap = new int[parent.Count];
            var comps = new List<Component>();
            for (int i = 1; i < parent.Count; i++)
            {
                int root = Find(parent, i);
                if (remap[root] == 0)
                {
                    var c = new Component { Id = comps.Count + 1, Left = int.MaxValue, Top = int.MaxValue, Right = -1, Bottom = -1 };
                    comps.Add(c);
                    remap[root] = c.Id;
                }
                remap[i] = remap[root];
            }

            for (int y = 0; y < height; y++)
            {
                int row = y * width;
                for (int x = 0; x < width; x++)
                {
                    int l = labels[row + x];
                    if (l == 0) continue;
                    int id = remap[l];
                    labels[row + x] = id;
                    var c = comps[id - 1];
                    c.Area++;
                    if (x < c.Left) c.Left = x;
                    if (x > c.Right) c.Right = x;
                    if (y < c.Top) c.Top = y;
                    if (y > c.Bottom) c.Bottom = y;
                }
            }
            return new ComponentMap(width, height, labels, comps);
        }

        private static void Merge(List<int> parent, ref int best, int label)
        {
            if (label == 0) return;
            if (best == 0) best = label;
            else if (label != best) Union(parent, best, label);
        }

        private static int Find(List<int> parent, int i)
        {
            while (parent[i] != i)
            {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        }

        private static void Union(List<int> parent, int a, int b)
        {
            int ra = Find(parent, a), rb = Find(parent, b);
            if (ra != rb) parent[Math.Max(ra, rb)] = Math.Min(ra, rb);
        }

        /// <summary>
        /// Ink of the given components inside a rectangle, as floats (1 = ink), so that strokes from
        /// neighbouring characters that poke into the rectangle are left out.
        /// </summary>
        public float[] ExtractInk(ICollection<int> ids, int left, int top, int width, int height)
        {
            var ink = new float[width * height];
            for (int y = 0; y < height; y++)
            {
                int sy = top + y;
                if (sy < 0 || sy >= Height) continue;
                for (int x = 0; x < width; x++)
                {
                    int sx = left + x;
                    if (sx < 0 || sx >= Width) continue;
                    int l = Labels[sy * Width + sx];
                    if (l != 0 && ids.Contains(l)) ink[y * width + x] = 1f;
                }
            }
            return ink;
        }
    }
}
