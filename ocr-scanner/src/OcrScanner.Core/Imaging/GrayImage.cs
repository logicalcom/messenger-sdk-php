using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

namespace OcrScanner.Imaging
{
    /// <summary>8-bit greyscale image. 0 = black, 255 = white.</summary>
    public sealed class GrayImage
    {
        public int Width { get; private set; }
        public int Height { get; private set; }
        public byte[] Data { get; private set; }

        public GrayImage(int width, int height)
        {
            Width = width;
            Height = height;
            Data = new byte[width * height];
        }

        public GrayImage(int width, int height, byte[] data)
        {
            if (data.Length != width * height) throw new ArgumentException("Pixel buffer size does not match dimensions.");
            Width = width;
            Height = height;
            Data = data;
        }

        public byte this[int x, int y]
        {
            get { return Data[y * Width + x]; }
            set { Data[y * Width + x] = value; }
        }

        public GrayImage Clone()
        {
            return new GrayImage(Width, Height, (byte[])Data.Clone());
        }

        /// <summary>Converts any System.Drawing image to greyscale (transparent areas become white).</summary>
        public static GrayImage FromBitmap(Image source)
        {
            return FromBitmap(source, 1);
        }

        private static readonly int[] WR = Table(299), WG = Table(587), WB = Table(114);

        private static int[] Table(int weight)
        {
            var t = new int[256];
            for (int i = 0; i < 256; i++) t[i] = i * weight;
            return t;
        }

        /// <summary>
        /// Converts to greyscale, averaging <paramref name="shrink"/> x <paramref name="shrink"/>
        /// blocks of pixels into one (shrinking while converting is much faster than afterwards).
        /// </summary>
        public static GrayImage FromBitmap(Image source, int shrink)
        {
            if (shrink < 1) shrink = 1;
            var bmp = source as Bitmap;
            if (bmp == null || Image.IsAlphaPixelFormat(source.PixelFormat) || (source.PixelFormat & PixelFormat.Indexed) != 0)
            {
                // Flatten onto white first.
                int sw = source.Width, sh = source.Height;
                using (var rgb = new Bitmap(sw, sh, PixelFormat.Format24bppRgb))
                {
                    using (var g = Graphics.FromImage(rgb))
                    {
                        g.Clear(Color.White);
                        g.InterpolationMode = InterpolationMode.NearestNeighbor;
                        g.PixelOffsetMode = PixelOffsetMode.Half;
                        g.DrawImage(source, new Rectangle(0, 0, sw, sh), 0, 0, sw, sh, GraphicsUnit.Pixel);
                    }
                    return FromRgb24(rgb, shrink);
                }
            }
            return FromRgb24(bmp, shrink);
        }

        private static GrayImage FromRgb24(Bitmap rgb, int shrink)
        {
            int w = rgb.Width, h = rgb.Height;
            int ow = Math.Max(1, w / shrink), oh = Math.Max(1, h / shrink);
            var result = new GrayImage(ow, oh);
            var data = rgb.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
            try
            {
                int stride = Math.Abs(data.Stride);
                var row = new byte[stride];
                var acc = new int[ow];
                int[] wr = WR, wg = WG, wb = WB;
                int div = shrink * shrink * 1000;
                for (int oy = 0; oy < oh; oy++)
                {
                    Array.Clear(acc, 0, ow);
                    for (int sy = 0; sy < shrink; sy++)
                    {
                        int y = oy * shrink + sy;
                        if (y >= h) y = h - 1;
                        Marshal.Copy(IntPtr.Add(data.Scan0, y * data.Stride), row, 0, stride);
                        int p = 0;
                        for (int ox = 0; ox < ow; ox++)
                        {
                            int sum = 0;
                            for (int sx = 0; sx < shrink; sx++, p += 3)
                                sum += wb[row[p]] + wg[row[p + 1]] + wr[row[p + 2]];
                            acc[ox] += sum;
                        }
                    }
                    int o = oy * ow;
                    for (int ox = 0; ox < ow; ox++) result.Data[o + ox] = (byte)((acc[ox] + div / 2) / div);
                }
            }
            finally
            {
                rgb.UnlockBits(data);
            }
            return result;
        }

        public Bitmap ToBitmap()
        {
            var bmp = new Bitmap(Width, Height, PixelFormat.Format24bppRgb);
            var data = bmp.LockBits(new Rectangle(0, 0, Width, Height), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
            try
            {
                int stride = Math.Abs(data.Stride);
                var row = new byte[stride];
                for (int y = 0; y < Height; y++)
                {
                    for (int x = 0; x < Width; x++)
                    {
                        byte v = Data[y * Width + x];
                        row[x * 3] = v; row[x * 3 + 1] = v; row[x * 3 + 2] = v;
                    }
                    Marshal.Copy(row, 0, IntPtr.Add(data.Scan0, y * data.Stride), stride);
                }
            }
            finally
            {
                bmp.UnlockBits(data);
            }
            return bmp;
        }

        /// <summary>Area-averaging resize (good quality for shrinking, acceptable for enlarging).</summary>
        public GrayImage Resize(int newWidth, int newHeight)
        {
            var src = new float[Data.Length];
            for (int i = 0; i < Data.Length; i++) src[i] = Data[i];
            var dst = Resampler.AreaResize(src, Width, Height, newWidth, newHeight);
            var result = new GrayImage(newWidth, newHeight);
            for (int i = 0; i < dst.Length; i++)
            {
                float v = dst[i];
                result.Data[i] = (byte)(v < 0 ? 0 : v > 255 ? 255 : v + 0.5f);
            }
            return result;
        }

        /// <summary>Rotates by a multiple of 90 degrees clockwise.</summary>
        public GrayImage RotateQuarterTurns(int quarterTurnsClockwise)
        {
            int q = ((quarterTurnsClockwise % 4) + 4) % 4;
            if (q == 0) return Clone();
            int nw = q == 2 ? Width : Height;
            int nh = q == 2 ? Height : Width;
            var r = new GrayImage(nw, nh);
            for (int y = 0; y < Height; y++)
            {
                for (int x = 0; x < Width; x++)
                {
                    int nx, ny;
                    if (q == 1) { nx = Height - 1 - y; ny = x; }
                    else if (q == 2) { nx = Width - 1 - x; ny = Height - 1 - y; }
                    else { nx = y; ny = Width - 1 - x; }
                    r.Data[ny * nw + nx] = Data[y * Width + x];
                }
            }
            return r;
        }

        /// <summary>Rotates by an arbitrary small angle (degrees, positive = clockwise), filling with white.</summary>
        public GrayImage Rotate(double degrees)
        {
            double rad = degrees * Math.PI / 180.0;
            double cos = Math.Cos(rad), sin = Math.Sin(rad);
            double cx = Width / 2.0, cy = Height / 2.0;
            var r = new GrayImage(Width, Height);
            System.Threading.Tasks.Parallel.For(0, Height, y =>
            {
                double dy = y - cy;
                // Inverse mapping: destination -> source, stepped along the row.
                double sx = cos * -cx + sin * dy + cx;
                double sy = -sin * -cx + cos * dy + cy;
                int row = y * Width;
                for (int x = 0; x < Width; x++, sx += cos, sy -= sin)
                    r.Data[row + x] = SampleBilinear(sx, sy);
            });
            return r;
        }

        private byte SampleBilinear(double x, double y)
        {
            int x0 = (int)Math.Floor(x), y0 = (int)Math.Floor(y);
            if (x0 < 0 || y0 < 0 || x0 >= Width - 1 || y0 >= Height - 1) return 255;
            double fx = x - x0, fy = y - y0;
            int i = y0 * Width + x0;
            double v = Data[i] * (1 - fx) * (1 - fy) + Data[i + 1] * fx * (1 - fy)
                     + Data[i + Width] * (1 - fx) * fy + Data[i + Width + 1] * fx * fy;
            return (byte)(v + 0.5);
        }
    }
}
