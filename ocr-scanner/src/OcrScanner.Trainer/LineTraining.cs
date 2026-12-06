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
    /// Training the line model (joined-up and printed text).
    ///
    ///   OcrScanner.Trainer.exe --lines --out line-model.bin
    ///       [--fonts training\fonts] [--addresses training\uk-addresses.tsv] [--words models\english-words.txt]
    ///       [--emnist C:\data\emnist] [--gnhk C:\data\gnhk\train_data] [--gnhk-test C:\data\gnhk\test_data]
    ///       [--samples C:\data\my-envelope-lines] [--init line-model.bin] [--steps 60000] [--batch 32]
    ///
    /// --samples: your own line images, each with a .txt file of the same name holding its text
    ///            (photo-of-a-line.jpg + photo-of-a-line.txt). These are weighted strongly.
    /// </summary>
    internal static class LineTraining
    {
        public const string DefaultSpec = "c16 p2x2 c32 p2x2 c64 p2x1 c96 p2x1 t192 t192d2 t192d4";

        internal sealed class Sources
        {
            public AddressText Text;
            public LineSynth Synth;
            public LineSynth TestSynth;
            public GnhkData Gnhk;
            public List<LineSample> User = new List<LineSample>();
            public List<LineSample> GnhkTest = new List<LineSample>();
            public double PGnhk, PHand, PPrint, PEmnist, PUser;
        }

        internal static Sources Load(Func<string, string, string> get, Func<string, bool> has, int downsample, Action<string> log)
        {
            var s = new Sources();
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string fonts = get("--fonts", FirstExisting(Path.Combine(root, "training", "fonts"), Path.Combine("training", "fonts")));
            string addresses = get("--addresses", FirstExisting(Path.Combine(root, "training", "uk-addresses.tsv"), Path.Combine("training", "uk-addresses.tsv")));
            string words = get("--words", FirstExisting(Path.Combine(root, "english-words.txt"), Path.Combine("models", "english-words.txt")));
            s.Text = new AddressText(addresses, words);
            log("Address lines from " + (addresses ?? "(built-in only)") + ": " + s.Text.AddressCount + " postcodes/streets");

            List<Sample> emnist = null;
            string emnistDir = get("--emnist", null);
            if (emnistDir != null)
            {
                emnist = EmnistReader.Load(emnistDir, "train");
                log("EMNIST: " + emnist.Count + " handwritten characters");
            }
            var printFonts = has("--no-print") ? new List<string>() : FontSampleGenerator.UsableFontFamilies();
            var handNames = LineSynth.HandFamilyNames(fonts);
            printFonts = printFonts.Where(n => !handNames.Contains(n)).ToList();
            // About one handwriting font in ten is kept back to measure reading of unseen handwriting styles.
            s.Synth = new LineSynth(fonts, printFonts.Where((f, i) => i % 7 != 3).ToList(), emnist, downsample, n => Stable(n) % 10 == 3);
            s.TestSynth = new LineSynth(fonts, printFonts.Where((f, i) => i % 7 == 3).ToList(), null, downsample, n => Stable(n) % 10 != 3);
            log("Handwriting fonts: " + s.Synth.HandFontCount + " for training, " + s.TestSynth.HandFontCount + " held back for testing; printed fonts: " + s.Synth.PrintFontCount);

            string gnhk = get("--gnhk", null);
            if (gnhk != null)
            {
                log("Loading real handwriting from " + gnhk);
                s.Gnhk = new GnhkData(gnhk, downsample, log);
                log("  " + s.Gnhk.LineCount + " lines, " + s.Gnhk.WordCount + " words");
            }
            string gnhkTest = get("--gnhk-test", null);
            if (gnhkTest != null)
            {
                var t = new GnhkData(gnhkTest, downsample, log);
                s.GnhkTest = t.TestSet(1500, 99);
                log("  real handwriting test lines: " + s.GnhkTest.Count);
            }
            string user = get("--samples", null);
            if (user != null)
            {
                s.User = LoadUserLines(user, downsample, log);
                log("Your own line samples: " + s.User.Count);
            }

            s.PGnhk = s.Gnhk != null ? 0.32 : 0;
            s.PUser = s.User.Count > 0 ? 0.15 : 0;
            s.PHand = s.Synth.HandFontCount > 0 ? 0.30 : 0;
            s.PPrint = s.Synth.PrintFontCount > 0 ? 0.13 : 0;
            s.PEmnist = s.Synth.HasEmnist ? 0.10 : 0;
            double sum = s.PGnhk + s.PUser + s.PHand + s.PPrint + s.PEmnist;
            if (sum <= 0) throw new InvalidOperationException("No training data: give --fonts, --gnhk, --emnist or --samples.");
            s.PGnhk /= sum; s.PUser /= sum; s.PHand /= sum; s.PPrint /= sum; s.PEmnist /= sum;
            return s;
        }

        private static int Stable(string s)
        {
            int h = 17;
            foreach (char c in s.ToLowerInvariant()) h = unchecked(h * 31 + c);
            return h & 0x7fffffff;
        }

        private static string FirstExisting(params string[] paths)
        {
            foreach (string p in paths) if (File.Exists(p) || Directory.Exists(p)) return p;
            return null;
        }

        internal static LineSample Draw(Sources s, Random r)
        {
            for (int attempt = 0; attempt < 10; attempt++)
            {
                double k = r.NextDouble();
                LineSample sample;
                if ((k -= s.PGnhk) < 0) sample = s.Gnhk.Sample(r);
                else if ((k -= s.PUser) < 0) sample = s.User[r.Next(s.User.Count)];
                else if ((k -= s.PHand) < 0) sample = s.Synth.Make(LineSynth.Kind.HandFont, s.Text.Next(r), r);
                else if ((k -= s.PPrint) < 0) sample = s.Synth.Make(LineSynth.Kind.PrintFont, s.Text.Next(r), r);
                else sample = s.Synth.Make(LineSynth.Kind.Emnist, s.Text.Next(r), r);
                if (sample != null) return sample;
            }
            return null;
        }

        /// <summary>Fixed synthetic test lines from fonts that are never trained on.</summary>
        internal static List<LineSample> SynthTest(Sources s, LineSynth.Kind kind, int n, int seed)
        {
            var r = new Random(seed);
            var list = new List<LineSample>();
            for (int i = 0; i < n * 3 && list.Count < n; i++)
            {
                var sample = s.TestSynth.Make(kind, s.Text.Next(r), r);
                if (sample != null) list.Add(sample);
            }
            return list;
        }

        internal static List<LineSample> LoadUserLines(string folder, int downsample, Action<string> log)
        {
            var list = new List<LineSample>();
            var r = new Random(5);
            foreach (string txt in Directory.GetFiles(folder, "*.txt", SearchOption.AllDirectories))
            {
                string img = new[] { ".jpg", ".jpeg", ".png", ".tif", ".bmp" }.Select(e => Path.ChangeExtension(txt, e)).FirstOrDefault(File.Exists);
                if (img == null) continue;
                string text = File.ReadAllText(txt).Trim();
                if (text.Contains("\n")) { log("  skipped (more than one line of text): " + txt); continue; }
                GrayImage gray;
                using (var bmp = Image.FromFile(img)) gray = GrayImage.FromBitmap(bmp);
                var s = LineSynth.Finish(gray, text, r, downsample);
                if (s == null) { log("  skipped (could not prepare): " + img); continue; }
                list.Add(s);
            }
            return list;
        }

        /// <summary>Character error rate of greedy decoding on a fixed test set.</summary>
        internal static double Cer(LineNet net, List<LineSample> test, out string example)
        {
            example = null;
            if (test.Count == 0) return double.NaN;
            long errors = 0, chars = 0;
            int threads = Environment.ProcessorCount;
            var errs = new long[threads];
            var lens = new long[threads];
            var examples = new string[threads];
            Parallel.For(0, threads, t =>
            {
                var ws = net.CreateWorkspace();
                for (int i = t; i < test.Count; i += threads)
                {
                    var s = test[i];
                    net.Forward(s.Image, s.Width, ws);
                    string got = net.Decode(ws).Text;
                    errs[t] += Levenshtein(got, s.Text);
                    lens[t] += s.Text.Length;
                    if (i < threads * 3 && examples[t] == null && got != s.Text) examples[t] = "\"" + s.Text + "\" -> \"" + got + "\"";
                }
            });
            for (int t = 0; t < threads; t++) { errors += errs[t]; chars += lens[t]; }
            example = examples.FirstOrDefault(e => e != null);
            return chars == 0 ? double.NaN : (double)errors / chars;
        }

        internal static int Levenshtein(string a, string b)
        {
            var prev = new int[b.Length + 1];
            var cur = new int[b.Length + 1];
            for (int j = 0; j <= b.Length; j++) prev[j] = j;
            for (int i = 1; i <= a.Length; i++)
            {
                cur[0] = i;
                for (int j = 1; j <= b.Length; j++)
                    cur[j] = Math.Min(Math.Min(prev[j] + 1, cur[j - 1] + 1), prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1));
                var t = prev; prev = cur; cur = t;
            }
            return prev[b.Length];
        }

        // ------------------------------------------------------------------ in-process training

        public static int Run(Func<string, string, string> get, Func<string, bool> has, Action<string> log)
        {
            string output = get("--out", "line-model.bin");
            int steps = int.Parse(get("--steps", "60000"), CultureInfo.InvariantCulture);
            int batch = int.Parse(get("--batch", "32"), CultureInfo.InvariantCulture);
            int threads = int.Parse(get("--threads", Environment.ProcessorCount.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
            float lr = float.Parse(get("--lr", "0.001"), CultureInfo.InvariantCulture);
            string init = get("--init", null);
            string spec = get("--spec", DefaultSpec);

            LineNet net = init != null ? LineNet.Load(init) : new LineNet(spec, LineCharacters.Labels);
            if (net.Labels != LineCharacters.Labels) throw new InvalidOperationException("Model characters differ from this build's.");
            log("Line model: " + net.Spec + ", " + net.Parameters.Length + " weights");

            var sources = Load(get, has, net.Downsample, log);
            var testHand = SynthTest(sources, LineSynth.Kind.HandFont, 600, 11);
            var testPrint = SynthTest(sources, LineSynth.Kind.PrintFont, 400, 12);

            var trainer = new LineNetTrainer(net, threads) { LearningRate = lr };
            var sw = Stopwatch.StartNew();
            double lossAvg = 0;
            double best = double.MaxValue;
            int evalEvery = Math.Max(500, steps / 30);
            for (int step = 1; step <= steps; step++)
            {
                // Learning rate: warm up, then cosine decay.
                double progress = (double)step / steps;
                trainer.LearningRate = (float)(lr * Math.Min(1.0, step / 500.0) * (0.05 + 0.95 * 0.5 * (1 + Math.Cos(Math.PI * progress))));
                trainer.TrainBatch(batch, (i, rng) => Draw(sources, rng));
                lossAvg = step == 1 ? trainer.LastLoss : lossAvg * 0.98 + trainer.LastLoss * 0.02;
                if (step % 50 == 0)
                    Console.Write("\r  step {0}/{1} loss {2:F3} {3:F1} lines/s   ", step, steps, lossAvg, step * batch / sw.Elapsed.TotalSeconds);
                if (step % evalEvery == 0 || step == steps)
                {
                    Console.WriteLine();
                    string ex1, ex2, ex3;
                    double real = Cer(net, sources.GnhkTest, out ex1);
                    double hand = Cer(net, testHand, out ex2);
                    double print = Cer(net, testPrint, out ex3);
                    log(string.Format(CultureInfo.InvariantCulture,
                        "Step {0}: loss {1:F3}; character error rate: real handwriting {2:P1}, unseen handwriting fonts {3:P1}, unseen printed fonts {4:P1}",
                        step, lossAvg, real, hand, print));
                    if (ex1 != null) log("  e.g. " + ex1);
                    double score = (double.IsNaN(real) ? 0 : real * 2) + hand + print;
                    if (score <= best)
                    {
                        best = score;
                        net.Save(output);
                        log("  saved " + output);
                    }
                }
            }
            return 0;
        }

        // ------------------------------------------------------------------ sample streaming

        /// <summary>
        /// Writes training lines to standard output (binary) for an external training process:
        /// int32 width, int32 n, n x int32 class ids, then 32 x width bytes (ink 0..255).
        /// With --emit-test FILE, writes the fixed test sets to FILE instead.
        /// </summary>
        public static int Emit(Func<string, string, string> get, Func<string, bool> has, Action<string> log)
        {
            int downsample = 4;
            int threads = int.Parse(get("--threads", "2"), CultureInfo.InvariantCulture);
            var sources = Load(get, has, downsample, log);
            string testFile = get("--emit-test", null);
            if (testFile != null)
            {
                using (var fs = File.Create(testFile))
                using (var bw = new BinaryWriter(fs))
                {
                    WriteSet(bw, "real", sources.GnhkTest);
                    WriteSet(bw, "handfont", SynthTest(sources, LineSynth.Kind.HandFont, 600, 11));
                    WriteSet(bw, "print", SynthTest(sources, LineSynth.Kind.PrintFont, 400, 12));
                }
                log("test sets written to " + testFile);
                return 0;
            }

            var stdout = new BinaryWriter(Console.OpenStandardOutput());
            var gate = new object();
            Parallel.For(0, threads, t =>
            {
                var r = new Random(Guid.NewGuid().GetHashCode());
                while (true)
                {
                    var s = Draw(sources, r);
                    if (s == null) continue;
                    lock (gate)
                    {
                        try { WriteSample(stdout, s); }
                        catch (IOException) { return; }
                    }
                }
            });
            return 0;
        }

        private static void WriteSet(BinaryWriter bw, string name, List<LineSample> set)
        {
            bw.Write(name);
            bw.Write(set.Count);
            foreach (var s in set)
            {
                bw.Write(s.Text);
                WriteSample(bw, s);
            }
        }

        internal static void WriteSample(BinaryWriter bw, LineSample s)
        {
            bw.Write(s.Width);
            bw.Write(s.Target.Length);
            foreach (int id in s.Target) bw.Write(id);
            var bytes = new byte[LineNet.InputHeight * s.Width];
            for (int i = 0; i < bytes.Length; i++) bytes[i] = (byte)(Math.Max(0f, Math.Min(1f, s.Image[i])) * 255 + 0.5f);
            bw.Write(bytes);
            bw.Flush();
        }
    }
}
