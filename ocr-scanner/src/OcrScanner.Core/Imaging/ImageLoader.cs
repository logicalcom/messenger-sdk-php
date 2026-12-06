using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;

namespace OcrScanner.Imaging
{
    /// <summary>
    /// Loads images, applying the EXIF orientation that phone cameras write. JPEGs are decoded by
    /// <see cref="JpegDecoder"/>; other formats (PNG, BMP, GIF, multi-page TIFF) by System.Drawing.
    /// </summary>
    public static class ImageLoader
    {
        private const int ExifOrientationTag = 0x0112;

        public static List<GrayImage> Load(string path)
        {
            return Load(File.ReadAllBytes(path), 0);
        }

        /// <summary>
        /// Loads an image already in memory. When <paramref name="minLongSide"/> is above zero, a
        /// large picture is shrunk by 2, 4 or 8 while decoding, as long as its longer side stays at
        /// least that many pixels (a 12-megapixel phone photo becomes 2000 x 1500 with 1600).
        /// JPEGs go through <see cref="JpegDecoder"/> (brightness only, fast); anything it can't
        /// read, and other formats, through System.Drawing.
        /// </summary>
        public static List<GrayImage> Load(byte[] bytes, int minLongSide)
        {
            if (bytes.Length > 3 && bytes[0] == 0xFF && bytes[1] == 0xD8)
            {
                int w, h;
                if (JpegDecoder.TryReadSize(bytes, out w, out h))
                {
                    int scale = ChooseScale(Math.Max(w, h), minLongSide);
                    try
                    {
                        int orientation;
                        var gray = JpegDecoder.Decode(bytes, scale, out orientation);
                        return new List<GrayImage> { Orient(gray, orientation) };
                    }
                    catch (NotSupportedException) { }
                    catch (InvalidDataException) { }
                    catch (IndexOutOfRangeException) { }
                }
            }
            return LoadWithGdi(bytes, minLongSide);
        }

        private static int ChooseScale(int longSide, int minLongSide)
        {
            if (minLongSide <= 0) return 1;
            int scale = 1;
            while (scale < 8 && longSide / (scale * 2) >= minLongSide) scale *= 2;
            return scale;
        }

        private static List<GrayImage> LoadWithGdi(byte[] bytes, int minLongSide)
        {
            var pages = new List<GrayImage>();
            using (var ms = new MemoryStream(bytes))
            using (var image = Image.FromStream(ms))
            {
                int frames = 1;
                try
                {
                    frames = image.GetFrameCount(FrameDimension.Page);
                }
                catch (Exception)
                {
                    frames = 1;
                }

                for (int f = 0; f < Math.Max(1, frames); f++)
                {
                    if (frames > 1) image.SelectActiveFrame(FrameDimension.Page, f);
                    var gray = GrayImage.FromBitmap(image, ChooseScale(Math.Max(image.Width, image.Height), minLongSide));
                    pages.Add(ApplyExifOrientation(image, gray));
                }
            }
            return pages;
        }

        private static GrayImage ApplyExifOrientation(Image image, GrayImage gray)
        {
            int orientation = 1;
            try
            {
                foreach (int id in image.PropertyIdList)
                {
                    if (id != ExifOrientationTag) continue;
                    var item = image.GetPropertyItem(id);
                    if (item.Value != null && item.Value.Length >= 2) orientation = BitConverter.ToUInt16(item.Value, 0);
                }
            }
            catch (Exception)
            {
                return gray;
            }

            return Orient(gray, orientation);
        }

        /// <summary>Applies an EXIF orientation value (1-8) to an image.</summary>
        public static GrayImage Orient(GrayImage gray, int orientation)
        {
            switch (orientation)
            {
                case 3: return gray.RotateQuarterTurns(2);
                case 6: return gray.RotateQuarterTurns(1);
                case 8: return gray.RotateQuarterTurns(3);
                case 2: return Mirror(gray);
                case 4: return Mirror(gray.RotateQuarterTurns(2));
                case 5: return Mirror(gray.RotateQuarterTurns(1));
                case 7: return Mirror(gray.RotateQuarterTurns(3));
                default: return gray;
            }
        }

        private static GrayImage Mirror(GrayImage g)
        {
            var r = new GrayImage(g.Width, g.Height);
            for (int y = 0; y < g.Height; y++)
                for (int x = 0; x < g.Width; x++)
                    r.Data[y * g.Width + x] = g.Data[y * g.Width + g.Width - 1 - x];
            return r;
        }
    }
}
