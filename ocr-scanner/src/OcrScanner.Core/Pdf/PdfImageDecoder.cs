using System;
using System.Drawing;
using System.IO;
using OcrScanner.Imaging;

namespace OcrScanner.Pdf
{
    /// <summary>Decodes PDF image XObjects and inline images to greyscale.</summary>
    public static class PdfImageDecoder
    {
        /// <param name="dict">Image dictionary (inline-image abbreviations already expanded).</param>
        /// <param name="raw">Stream data before filters.</param>
        /// <param name="resources">Resources used to look up named colour spaces.</param>
        public static GrayImage Decode(PdfDocument doc, PdfDictionary dict, byte[] raw, PdfDictionary resources)
        {
            int width = PdfValue.ToInt(doc.Resolve(dict.Get("Width")));
            int height = PdfValue.ToInt(doc.Resolve(dict.Get("Height")));
            if (width <= 0 || height <= 0) throw new InvalidDataException("Image has no size.");
            if ((long)width * height > 200L * 1000 * 1000) throw new NotSupportedException("Image too large.");

            bool imageMask = doc.Resolve(dict.Get("ImageMask")) is bool && (bool)doc.Resolve(dict.Get("ImageMask"));
            var decodeArr = doc.Resolve(dict.Get("Decode")) as PdfArray;

            DecodedStream decoded = PdfFilters.Decode(doc, dict, raw);

            if (decoded.ImageFilter == "DCTDecode")
            {
                GrayImage img;
                using (var ms = new MemoryStream(decoded.Data))
                using (var bmp = Image.FromStream(ms))
                {
                    img = GrayImage.FromBitmap(bmp);
                }
                if (decodeArr != null && decodeArr.Count >= 2 && PdfValue.ToDouble(doc.Resolve(decodeArr[0])) > PdfValue.ToDouble(doc.Resolve(decodeArr[1])))
                {
                    Invert(img);
                }
                return img;
            }
            if (decoded.ImageFilter == "JPXDecode")
                throw new NotSupportedException("JPEG 2000 images (JPXDecode) are not supported.");
            if (decoded.ImageFilter == "JBIG2Decode")
                throw new NotSupportedException("JBIG2 images are not supported.");

            int bpc;
            ColorSpace cs;
            byte[] samples = decoded.Data;

            if (decoded.ImageFilter == "CCITTFaxDecode")
            {
                var p = decoded.ImageFilterParms ?? new PdfDictionary();
                int k = PdfValue.ToInt(doc.Resolve(p.Get("K")));
                int columns = PdfValue.ToInt(doc.Resolve(p.Get("Columns")), 1728);
                int rows = PdfValue.ToInt(doc.Resolve(p.Get("Rows")), height);
                bool blackIs1 = doc.Resolve(p.Get("BlackIs1")) is bool && (bool)doc.Resolve(p.Get("BlackIs1"));
                bool align = doc.Resolve(p.Get("EncodedByteAlign")) is bool && (bool)doc.Resolve(p.Get("EncodedByteAlign"));
                int got;
                byte[] black = CcittFaxDecoder.Decode(decoded.Data, k, columns, rows, align, out got);

                // Express as 8-bit samples of a 1-component image: sample 0 = black unless BlackIs1.
                var gray = new GrayImage(width, height);
                for (int i = 0; i < gray.Data.Length; i++) gray.Data[i] = 255;
                bool invert = decodeArr != null && decodeArr.Count >= 2 && PdfValue.ToDouble(doc.Resolve(decodeArr[0])) > PdfValue.ToDouble(doc.Resolve(decodeArr[1]));
                // A fax "black" pixel is sample 0 unless BlackIs1. Sample 0 is black for DeviceGray and
                // "paint" for an image mask, so both cases agree; a reversed /Decode array flips it.
                bool paintBlack = !blackIs1;
                if (invert) paintBlack = !paintBlack;
                int w = Math.Min(width, columns);
                for (int y = 0; y < Math.Min(height, got); y++)
                {
                    for (int x = 0; x < w; x++)
                    {
                        bool isBlackBit = black[y * columns + x] != 0;
                        gray.Data[y * width + x] = (isBlackBit == paintBlack) ? (byte)0 : (byte)255;
                    }
                }
                return gray;
            }

            if (imageMask)
            {
                bpc = 1;
                cs = ColorSpace.Gray;
            }
            else
            {
                bpc = PdfValue.ToInt(doc.Resolve(dict.Get("BitsPerComponent")), 8);
                cs = ColorSpace.Resolve(doc, dict.Get("ColorSpace"), resources);
            }

            int comps = cs.Components;
            int maxVal = (1 << Math.Min(bpc, 16)) - 1;
            double[] dmin = new double[comps], dmax = new double[comps];
            for (int c = 0; c < comps; c++)
            {
                dmin[c] = 0;
                dmax[c] = cs.IsIndexed ? maxVal : 1;
                if (decodeArr != null && decodeArr.Count >= 2 * c + 2)
                {
                    dmin[c] = PdfValue.ToDouble(doc.Resolve(decodeArr[2 * c]));
                    dmax[c] = PdfValue.ToDouble(doc.Resolve(decodeArr[2 * c + 1]));
                }
            }

            int rowBits = width * comps * bpc;
            int rowBytes = (rowBits + 7) / 8;
            var result = new GrayImage(width, height);
            var values = new double[comps];

            for (int y = 0; y < height; y++)
            {
                int rowStart = y * rowBytes;
                if (rowStart >= samples.Length)
                {
                    for (int x = 0; x < width; x++) result.Data[y * width + x] = 255;
                    continue;
                }
                long bitPos = (long)rowStart * 8;
                for (int x = 0; x < width; x++)
                {
                    for (int c = 0; c < comps; c++)
                    {
                        int s = ReadSample(samples, bitPos, bpc);
                        bitPos += bpc;
                        values[c] = dmin[c] + s * (dmax[c] - dmin[c]) / maxVal;
                    }
                    byte g;
                    if (imageMask)
                    {
                        // Painted where the decoded value is 0.
                        g = values[0] < 0.5 ? (byte)0 : (byte)255;
                    }
                    else
                    {
                        g = cs.ToGray(values);
                    }
                    result.Data[y * width + x] = g;
                }
            }
            return result;
        }

        private static int ReadSample(byte[] data, long bitPos, int bpc)
        {
            long byteIndex = bitPos >> 3;
            if (byteIndex >= data.Length) return 0;
            switch (bpc)
            {
                case 8:
                    return data[byteIndex];
                case 16:
                    return byteIndex + 1 < data.Length ? (data[byteIndex] << 8) | data[byteIndex + 1] : data[byteIndex] << 8;
                case 1:
                case 2:
                case 4:
                    int shift = 8 - (int)(bitPos & 7) - bpc;
                    return (data[byteIndex] >> shift) & ((1 << bpc) - 1);
                default:
                    // Unusual depths (e.g. 12): read bit by bit.
                    int v = 0;
                    for (int i = 0; i < bpc; i++)
                    {
                        long p = bitPos + i;
                        if ((p >> 3) >= data.Length) return v;
                        v = (v << 1) | ((data[p >> 3] >> (7 - (int)(p & 7))) & 1);
                    }
                    return v;
            }
        }

        private static void Invert(GrayImage img)
        {
            for (int i = 0; i < img.Data.Length; i++) img.Data[i] = (byte)(255 - img.Data[i]);
        }
    }

    /// <summary>Colour spaces reduced to "how do I get a grey level".</summary>
    internal sealed class ColorSpace
    {
        public int Components;
        public bool IsIndexed;
        private Kind _kind;
        private ColorSpace _base;
        private byte[] _lookup;
        private int _hival;

        private enum Kind { Gray, Rgb, Cmyk, Lab, Indexed, Tint }

        public static readonly ColorSpace Gray = new ColorSpace { Components = 1, _kind = Kind.Gray };
        private static readonly ColorSpace Rgb = new ColorSpace { Components = 3, _kind = Kind.Rgb };
        private static readonly ColorSpace Cmyk = new ColorSpace { Components = 4, _kind = Kind.Cmyk };

        public static ColorSpace Resolve(PdfDocument doc, object o, PdfDictionary resources, int depth = 0)
        {
            o = doc.Resolve(o);
            if (o == null || depth > 8) return Gray;
            string name = PdfValue.NameOf(o);
            if (name != null)
            {
                switch (name)
                {
                    case "DeviceGray": case "G": case "CalGray": return Gray;
                    case "DeviceRGB": case "RGB": case "CalRGB": return Rgb;
                    case "DeviceCMYK": case "CMYK": return Cmyk;
                }
                // Named resource.
                var csRes = resources == null ? null : doc.ResolveDict(resources.Get("ColorSpace"));
                if (csRes != null && csRes.ContainsKey(name)) return Resolve(doc, csRes.Get(name), resources, depth + 1);
                return Gray;
            }

            var arr = o as PdfArray;
            if (arr == null || arr.Count == 0) return Gray;
            string family = PdfValue.NameOf(doc.Resolve(arr[0]));
            switch (family)
            {
                case "DeviceGray": case "G": case "CalGray": return Gray;
                case "DeviceRGB": case "RGB": case "CalRGB": return Rgb;
                case "DeviceCMYK": case "CMYK": return Cmyk;
                case "Lab": return new ColorSpace { Components = 3, _kind = Kind.Lab };
                case "ICCBased":
                {
                    var s = arr.Count > 1 ? doc.Resolve(arr[1]) as PdfStream : null;
                    int n = s == null ? 3 : PdfValue.ToInt(doc.Resolve(s.Dictionary.Get("N")), 3);
                    if (s != null && s.Dictionary.ContainsKey("Alternate")) return Resolve(doc, s.Dictionary.Get("Alternate"), resources, depth + 1);
                    return n == 1 ? Gray : n == 4 ? Cmyk : Rgb;
                }
                case "Indexed":
                case "I":
                {
                    if (arr.Count < 4) return Gray;
                    var b = Resolve(doc, arr[1], resources, depth + 1);
                    int hival = PdfValue.ToInt(doc.Resolve(arr[2]));
                    object lk = doc.Resolve(arr[3]);
                    byte[] lookup = lk is PdfString ? ((PdfString)lk).Bytes : lk is PdfStream ? doc.DecodeStream((PdfStream)lk).Data : new byte[0];
                    return new ColorSpace { Components = 1, IsIndexed = true, _kind = Kind.Indexed, _base = b, _lookup = lookup, _hival = hival };
                }
                case "Separation":
                    return new ColorSpace { Components = 1, _kind = Kind.Tint };
                case "DeviceN":
                {
                    var names = arr.Count > 1 ? doc.Resolve(arr[1]) as PdfArray : null;
                    return new ColorSpace { Components = names == null ? 1 : Math.Max(1, names.Count), _kind = Kind.Tint };
                }
                default:
                    return Gray;
            }
        }

        public byte ToGray(double[] v)
        {
            double g;
            switch (_kind)
            {
                case Kind.Gray:
                    g = v[0];
                    break;
                case Kind.Rgb:
                    g = 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2];
                    break;
                case Kind.Cmyk:
                {
                    double k = v[3];
                    double r = (1 - v[0]) * (1 - k), gr = (1 - v[1]) * (1 - k), b = (1 - v[2]) * (1 - k);
                    g = 0.299 * r + 0.587 * gr + 0.114 * b;
                    break;
                }
                case Kind.Lab:
                    g = v[0] / 100.0;
                    break;
                case Kind.Tint:
                {
                    double t = 0;
                    for (int i = 0; i < Components; i++) t += v[i];
                    g = 1 - t / Components;
                    break;
                }
                case Kind.Indexed:
                {
                    int index = Math.Max(0, Math.Min(_hival, (int)Math.Round(v[0])));
                    int n = _base.Components;
                    var bv = new double[n];
                    for (int i = 0; i < n; i++)
                    {
                        int p = index * n + i;
                        bv[i] = p < _lookup.Length ? _lookup[p] / 255.0 : 0;
                    }
                    if (_base._kind == Kind.Lab) bv[0] *= 100;
                    return _base.ToGray(bv);
                }
                default:
                    g = v[0];
                    break;
            }
            g = g < 0 ? 0 : g > 1 ? 1 : g;
            return (byte)(g * 255 + 0.5);
        }
    }
}
