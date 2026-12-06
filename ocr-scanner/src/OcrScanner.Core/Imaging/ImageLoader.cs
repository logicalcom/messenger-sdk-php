using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;

namespace OcrScanner.Imaging
{
    /// <summary>
    /// Loads JPEG, PNG, BMP, GIF and TIFF (including multi-page TIFF) using System.Drawing,
    /// applying the EXIF orientation that phone cameras write.
    /// </summary>
    public static class ImageLoader
    {
        private const int ExifOrientationTag = 0x0112;

        public static List<GrayImage> Load(string path)
        {
            var pages = new List<GrayImage>();
            // Read into memory first so the file is not locked while we work.
            using (var ms = new MemoryStream(File.ReadAllBytes(path)))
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
                    var gray = GrayImage.FromBitmap(image);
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
