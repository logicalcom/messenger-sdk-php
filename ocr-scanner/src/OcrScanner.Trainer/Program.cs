using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using OcrScanner.Imaging;
using OcrScanner.NeuralNet;
using OcrScanner.Recognition;

namespace OcrScanner.Trainer
{
    /// <summary>
    /// Trains the character recognition model.
    ///
    ///   Line model (joined-up handwriting, whole lines): see LineTraining.
    ///   OcrScanner.Trainer.exe --lines --out line-model.bin [--gnhk ...] [--emnist ...] [--samples ...]
    ///
    ///   Character model:
    ///   OcrScanner.Trainer.exe --emnist C:\data\emnist --out ocr-model.bin [--epochs 8]
    ///                          [--samples C:\data\my-handwriting] [--init existing-model.bin]
    ///
    /// --emnist   folder with the emnist-balanced-* files (handwriting)
    /// --samples  optional folder of your own labelled character images, one sub-folder per
    ///            character, to tune the model to a particular person's writing (see README)
    /// --no-fonts skip printed-font samples
    /// --init     start from an existing model (fine-tuning) instead of random weights
    /// </summary>
    internal static class Program
    {
        private static int Main(string[] args)
        {
            try
            {
                return Run(new Args(args));
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("Error: " + ex.Message);
                return 1;
            }
        }

        private static int Run(Args a)
        {
            if (a.Has("--lines")) return LineTraining.Run(a.Get, a.Has, Log);
            if (a.Has("--emit") || a.Has("--emit-test"))
                return LineTraining.Emit(a.Get, a.Has, m => Console.Error.WriteLine("[" + DateTime.Now.ToString("HH:mm:ss", CultureInfo.InvariantCulture) + "] " + m));

            string emnist = a.Get("--emnist", null);
            string output = a.Get("--out", "ocr-model.bin");
            int epochs = int.Parse(a.Get("--epochs", "8"), CultureInfo.InvariantCulture);
            int batch = int.Parse(a.Get("--batch", "128"), CultureInfo.InvariantCulture);
            int threads = int.Parse(a.Get("--threads", Environment.ProcessorCount.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
            int c1 = int.Parse(a.Get("--c1", "32"), CultureInfo.InvariantCulture);
            int c2 = int.Parse(a.Get("--c2", "64"), CultureInfo.InvariantCulture);
            int hidden = int.Parse(a.Get("--hidden", "256"), CultureInfo.InvariantCulture);
            float lr = float.Parse(a.Get("--lr", "0.001"), CultureInfo.InvariantCulture);
            int fontVariants = int.Parse(a.Get("--font-variants", "4"), CultureInfo.InvariantCulture);
            string samplesDir = a.Get("--samples", null);
            string init = a.Get("--init", null);
            bool useFonts = !a.Has("--no-fonts");

            var train = new List<Sample>();
            var testHand = new List<Sample>();
            var trainFonts = new List<Sample>();
            var testFonts = new List<Sample>();
            var userSamples = new List<Sample>();

            if (emnist != null)
            {
                Log("Loading EMNIST from " + emnist);
                train = EmnistReader.Load(emnist, "train");
                testHand = EmnistReader.Load(emnist, "test");
                Log("  " + train.Count + " training / " + testHand.Count + " test handwriting samples");
            }

            if (useFonts)
            {
                var families = FontSampleGenerator.UsableFontFamilies();
                Log("Rendering printed samples from " + families.Count + " fonts");
                // Hold back every 7th font to measure accuracy on fonts the model has never seen.
                var trainFam = families.Where((f, i) => i % 7 != 3).ToList();
                var testFam = families.Where((f, i) => i % 7 == 3).ToList();
                trainFonts = FontSampleGenerator.Generate(trainFam, fontVariants, 1, null);
                testFonts = FontSampleGenerator.Generate(testFam, 1, 2, null);
                Log("  " + trainFonts.Count + " training / " + testFonts.Count + " test printed samples");
            }

            if (samplesDir != null)
            {
                userSamples = LoadUserSamples(samplesDir);
                Log("Loaded " + userSamples.Count + " of your own samples from " + samplesDir);
            }

            if (train.Count + trainFonts.Count + userSamples.Count == 0)
            {
                throw new InvalidOperationException("No training data: pass --emnist and/or keep fonts enabled, or --samples.");
            }

            ConvNet net = init != null ? ConvNet.Load(init) : new ConvNet(c1, c2, hidden, CharacterSet.Labels);
            if (net.Labels != CharacterSet.Labels) throw new InvalidOperationException("Model labels differ from this build's character set.");
            var trainer = new NetTrainer(net, threads) { LearningRate = lr, Dropout = 0.3f };

            // Mix: handwriting most of the time, printed often, the user's own samples when present.
            double pUser = userSamples.Count > 0 ? 0.15 : 0;
            double pFont = trainFonts.Count == 0 ? 0 : (train.Count == 0 ? 1 - pUser : 0.35);
            int perEpoch = Math.Max(train.Count + trainFonts.Count, userSamples.Count * 10);
            int steps = perEpoch / batch;

            double best = -1;
            for (int epoch = 1; epoch <= epochs; epoch++)
            {
                var sw = Stopwatch.StartNew();
                double lossSum = 0, accSum = 0;
                for (int s = 0; s < steps; s++)
                {
                    trainer.TrainBatch(batch, (i, rng, image) =>
                    {
                        double r = rng.NextDouble();
                        List<Sample> pool = r < pUser ? userSamples : r < pUser + pFont ? trainFonts : train;
                        if (pool.Count == 0) pool = train.Count > 0 ? train : trainFonts.Count > 0 ? trainFonts : userSamples;
                        Sample sample = pool[rng.Next(pool.Count)];
                        Augmenter.Apply(sample.Pixels, image, rng);
                        return sample.Label;
                    });
                    lossSum += trainer.LastLoss;
                    accSum += trainer.LastAccuracy;
                    if ((s + 1) % 200 == 0)
                    {
                        Console.Write("\r  epoch {0} step {1}/{2} loss {3:F3} acc {4:P1}   ", epoch, s + 1, steps, lossSum / (s + 1), accSum / (s + 1));
                    }
                }
                Console.WriteLine();

                double handAcc = Evaluate(net, testHand);
                double fontAcc = Evaluate(net, testFonts);
                string scores = (testHand.Count > 0 ? string.Format(CultureInfo.InvariantCulture, ", handwriting test {0:P2}", handAcc) : "")
                              + (testFonts.Count > 0 ? string.Format(CultureInfo.InvariantCulture, ", unseen-font test {0:P2}", fontAcc) : "");
                Log(string.Format(CultureInfo.InvariantCulture, "Epoch {0}: train loss {1:F3}{2}, {3:F0}s",
                    epoch, lossSum / steps, scores, sw.Elapsed.TotalSeconds));

                double score = (testHand.Count > 0 ? handAcc : 0) + (testFonts.Count > 0 ? fontAcc : 0);
                if (score >= best)
                {
                    best = score;
                    net.Save(output);
                    Log("  saved " + output);
                }
                trainer.LearningRate *= 0.7f;
            }
            return 0;
        }

        private static double Evaluate(ConvNet net, List<Sample> samples)
        {
            if (samples.Count == 0) return double.NaN;
            int correct = 0;
            int threads = Environment.ProcessorCount;
            var counts = new int[threads];
            Parallel.For(0, threads, t =>
            {
                var ws = net.CreateWorkspace();
                for (int i = t; i < samples.Count; i += threads)
                {
                    float[] p = net.Predict(samples[i].Pixels, ws);
                    int arg = 0;
                    for (int k = 1; k < p.Length; k++) if (p[k] > p[arg]) arg = k;
                    if (arg == samples[i].Label) counts[t]++;
                }
            });
            foreach (int c in counts) correct += c;
            return (double)correct / samples.Count;
        }

        /// <summary>
        /// Loads images from sub-folders named after the character they show:
        /// "U+0041" (any character by code), "upper-A", "lower-a", or a single digit / symbol.
        /// Each image should hold one character, dark on light.
        /// </summary>
        private static List<Sample> LoadUserSamples(string root)
        {
            var result = new List<Sample>();
            foreach (string dir in Directory.GetDirectories(root))
            {
                char c = ParseFolderChar(Path.GetFileName(dir));
                int cls = c == '\0' ? -1 : CharacterSet.Labels.IndexOf(CharacterSet.ToLabel(c));
                if (cls < 0)
                {
                    Log("  skipping folder (unknown character): " + dir);
                    continue;
                }
                foreach (string file in Directory.GetFiles(dir))
                {
                    string ext = Path.GetExtension(file).ToLowerInvariant();
                    if (ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".bmp" && ext != ".tif" && ext != ".tiff" && ext != ".gif") continue;
                    using (var img = Image.FromFile(file))
                    {
                        var gray = GrayImage.FromBitmap(img);
                        var mask = Binarizer.Otsu(gray);
                        int x0 = gray.Width, y0 = gray.Height, x1 = -1, y1 = -1;
                        for (int y = 0; y < gray.Height; y++)
                            for (int x = 0; x < gray.Width; x++)
                                if (mask[y * gray.Width + x] != 0)
                                {
                                    if (x < x0) x0 = x;
                                    if (x > x1) x1 = x;
                                    if (y < y0) y0 = y;
                                    if (y > y1) y1 = y;
                                }
                        if (x1 < 0) continue;
                        int w = x1 - x0 + 1, h = y1 - y0 + 1;
                        var crop = GlyphNormalizer.CropMask(mask, gray.Width, x0, y0, w, h);
                        result.Add(new Sample(GlyphNormalizer.Normalize(crop, w, h), cls));
                    }
                }
            }
            return result;
        }

        private static char ParseFolderChar(string name)
        {
            if (name.StartsWith("U+", StringComparison.OrdinalIgnoreCase))
            {
                int code;
                if (int.TryParse(name.Substring(2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out code)) return (char)code;
                return '\0';
            }
            if (name.StartsWith("upper-", StringComparison.OrdinalIgnoreCase) && name.Length == 7) return char.ToUpperInvariant(name[6]);
            if (name.StartsWith("lower-", StringComparison.OrdinalIgnoreCase) && name.Length == 7) return char.ToLowerInvariant(name[6]);
            if (name.Length == 1 && !char.IsLetter(name[0])) return name[0];
            return '\0';
        }

        private static void Log(string message)
        {
            Console.WriteLine("[" + DateTime.Now.ToString("HH:mm:ss", CultureInfo.InvariantCulture) + "] " + message);
        }

        private sealed class Args
        {
            private readonly string[] _args;
            public Args(string[] args) { _args = args; }

            public bool Has(string name)
            {
                return _args.Any(x => string.Equals(x, name, StringComparison.OrdinalIgnoreCase));
            }

            public string Get(string name, string fallback)
            {
                for (int i = 0; i < _args.Length - 1; i++)
                {
                    if (string.Equals(_args[i], name, StringComparison.OrdinalIgnoreCase)) return _args[i + 1];
                }
                return fallback;
            }
        }
    }
}
