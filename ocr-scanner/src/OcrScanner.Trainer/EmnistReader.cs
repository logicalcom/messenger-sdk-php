using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using OcrScanner.Recognition;

namespace OcrScanner.Trainer
{
    /// <summary>
    /// Reads the EMNIST "balanced" handwriting set (IDX format, optionally .gz).
    /// Download: https://www.nist.gov/itl/products-and-services/emnist-dataset (the "gzip" archive),
    /// then extract the emnist-balanced-* files into one folder.
    /// </summary>
    internal static class EmnistReader
    {
        public static List<Sample> Load(string folder, string split)
        {
            string images = Find(folder, "emnist-balanced-" + split + "-images-idx3-ubyte");
            string labels = Find(folder, "emnist-balanced-" + split + "-labels-idx1-ubyte");
            string mappingPath = Path.Combine(folder, "emnist-balanced-mapping.txt");

            var mapping = new Dictionary<int, char>();
            foreach (var line in File.ReadAllLines(mappingPath))
            {
                var parts = line.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length == 2) mapping[int.Parse(parts[0])] = (char)int.Parse(parts[1]);
            }

            byte[] img = ReadAll(images);
            byte[] lab = ReadAll(labels);
            int count = ReadInt(img, 4);
            int rows = ReadInt(img, 8), cols = ReadInt(img, 12);
            if (rows != 28 || cols != 28) throw new InvalidDataException("Expected 28x28 EMNIST images.");

            var result = new List<Sample>(count);
            for (int n = 0; n < count; n++)
            {
                char c = mapping[lab[8 + n]];
                int cls = CharacterSet.Labels.IndexOf(CharacterSet.ToLabel(c));
                if (cls < 0) continue;

                var pixels = new float[784];
                int off = 16 + n * 784;
                // EMNIST images are stored transposed (column-major).
                for (int y = 0; y < 28; y++)
                    for (int x = 0; x < 28; x++)
                        pixels[y * 28 + x] = img[off + x * 28 + y] / 255f;
                result.Add(new Sample(pixels, cls));
            }
            return result;
        }

        private static string Find(string folder, string baseName)
        {
            string raw = Path.Combine(folder, baseName);
            if (File.Exists(raw)) return raw;
            if (File.Exists(raw + ".gz")) return raw + ".gz";
            throw new FileNotFoundException("EMNIST file not found: " + raw + "[.gz]");
        }

        private static byte[] ReadAll(string path)
        {
            if (!path.EndsWith(".gz", StringComparison.OrdinalIgnoreCase)) return File.ReadAllBytes(path);
            using (var fs = File.OpenRead(path))
            using (var gz = new GZipStream(fs, CompressionMode.Decompress))
            using (var ms = new MemoryStream())
            {
                gz.CopyTo(ms);
                return ms.ToArray();
            }
        }

        private static int ReadInt(byte[] b, int o)
        {
            return (b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3];
        }
    }

    internal sealed class Sample
    {
        public readonly float[] Pixels;
        public readonly int Label;

        public Sample(float[] pixels, int label)
        {
            Pixels = pixels;
            Label = label;
        }
    }
}
