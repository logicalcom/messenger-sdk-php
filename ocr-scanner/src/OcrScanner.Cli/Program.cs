using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using OcrScanner.Imaging;

namespace OcrScanner.Cli
{
    /// <summary>
    /// OcrScanner.exe [options] &lt;file or folder&gt; [more files...]
    ///
    ///   --model PATH        trained model (default: ocr-model.bin next to the exe, or models\ocr-model.bin)
    ///   --json              write JSON (lines, words, confidences, boxes) instead of plain text
    ///   --out PATH          write the result to a file (for several inputs: a folder, one file per input)
    ///   --binarize MODE     auto | otsu | sauvola
    ///   --no-deskew         do not straighten tilted pages
    ///   --keep-lines        do not remove ruled lines / form borders
    ///   --auto-rotate       try other orientations when a page reads badly (upside-down scans)
    ///   --words FILE        extra/alternative word list for correction (repeatable)
    ///   --no-words          disable word-list correction
    ///   --save-images DIR   save the cleaned black-and-white pages with detected lines marked
    /// </summary>
    internal static class Program
    {
        private static int Main(string[] args)
        {
            Console.OutputEncoding = new UTF8Encoding(false); // no byte-order mark in piped output
            if (args.Length == 0 || args.Contains("--help") || args.Contains("-h") || args.Contains("/?"))
            {
                PrintUsage();
                return args.Length == 0 ? 1 : 0;
            }

            var options = new ScanOptions();
            bool json = false;
            bool noWords = false;
            string outPath = null;
            var inputs = new List<string>();
            bool addressOnly = false;

            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i];
                switch (a.ToLowerInvariant())
                {
                    case "--model": options.ModelPath = Next(args, ref i, a); break;
                    case "--json": json = true; break;
                    case "--address": addressOnly = true; options.FindAddress = true; break;
                    case "--find-address": options.FindAddress = true; break;
                    case "--line-model": options.LineModelPath = Next(args, ref i, a); break;
                    case "--postcodes": options.PostcodesPath = Next(args, ref i, a); break;
                    case "--no-address": options.FindAddress = false; break;
                    case "--out": outPath = Next(args, ref i, a); break;
                    case "--no-deskew": options.Preprocess.Deskew = false; break;
                    case "--keep-lines": options.Preprocess.RemoveLines = false; break;
                    case "--auto-rotate": options.Preprocess.AutoRotate = true; break;
                    case "--save-images": options.Preprocess.DebugFolder = Next(args, ref i, a); break;
                    case "--words":
                        if (options.WordListPaths == null) options.WordListPaths = new List<string>();
                        options.WordListPaths.Add(Next(args, ref i, a));
                        break;
                    case "--no-words": options.WordListPaths = new List<string>(); noWords = true; break;
                    case "--binarize":
                        string m = Next(args, ref i, a).ToLowerInvariant();
                        options.Preprocess.Binarize = m == "otsu" ? BinarizeMethod.Otsu : m == "sauvola" ? BinarizeMethod.Sauvola : BinarizeMethod.Auto;
                        break;
                    default:
                        if (a.StartsWith("--", StringComparison.Ordinal))
                        {
                            Console.Error.WriteLine("Unknown option: " + a);
                            return 1;
                        }
                        inputs.Add(a);
                        break;
                }
            }

            if (!args.Any(x => string.Equals(x, "--model", StringComparison.OrdinalIgnoreCase)))
            {
                options.ModelPath = FindDefaultModel();
            }
            if (options.WordListPaths != null && !noWords)
            {
                // --words adds to the default list rather than replacing it.
                string defaultList = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(options.ModelPath)) ?? ".", "english-words.txt");
                if (File.Exists(defaultList)) options.WordListPaths.Insert(0, defaultList);
            }

            var files = new List<string>();
            foreach (string input in inputs)
            {
                if (Directory.Exists(input))
                {
                    files.AddRange(Directory.GetFiles(input).Where(Scanner.IsSupported).OrderBy(f => f, StringComparer.OrdinalIgnoreCase));
                }
                else if (File.Exists(input))
                {
                    files.Add(input);
                }
                else
                {
                    Console.Error.WriteLine("Not found: " + input);
                    return 1;
                }
            }
            if (files.Count == 0)
            {
                Console.Error.WriteLine("No JPEG files to scan.");
                return 1;
            }

            Scanner scanner;
            try
            {
                scanner = new Scanner(options);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine(ex.Message);
                return 1;
            }

            int failures = 0;
            bool outIsFolder = outPath != null && (files.Count > 1 || Directory.Exists(outPath));
            if (outIsFolder) Directory.CreateDirectory(outPath);

            foreach (string file in files)
            {
                Console.Error.WriteLine("Scanning " + file + " ...");
                var timer = System.Diagnostics.Stopwatch.StartNew();
                OcrDocument doc = scanner.Scan(file);
                Console.Error.WriteLine("  {0} ms", timer.ElapsedMilliseconds);
                if (doc.Error != null)
                {
                    Console.Error.WriteLine("  failed: " + doc.Error);
                    failures++;
                }
                foreach (var page in doc.Pages)
                {
                    string conf = page.Confidence.HasValue ? string.Format(CultureInfo.InvariantCulture, ", confidence {0:P0}", page.Confidence.Value) : "";
                    Console.Error.WriteLine("  page {0}: {1}{2}", page.PageNumber, "OCR", conf);
                    foreach (var w in page.Warnings) Console.Error.WriteLine("    warning: " + w);
                    if (page.Address != null)
                        Console.Error.WriteLine(string.Format(CultureInfo.InvariantCulture, "    address: postcode {0} ({1:P0}), street {2}, town {3}",
                            page.Address.Postcode, page.Address.PostcodeConfidence, page.Address.Street ?? "-", page.Address.Town ?? "-"));
                    else if (scanner.FindsAddresses)
                        Console.Error.WriteLine("    address: no UK postcode found");
                }

                string output = json ? doc.ToJson()
                    : addressOnly ? string.Join("\n\n", doc.Pages.Where(p => p.Address != null).Select(p => p.Address.Text))
                    : doc.Text;
                if (outPath == null)
                {
                    if (files.Count > 1 && !json) Console.WriteLine("===== " + file + " =====");
                    Console.WriteLine(output);
                }
                else
                {
                    string target = outIsFolder
                        ? Path.Combine(outPath, Path.GetFileNameWithoutExtension(file) + (json ? ".json" : ".txt"))
                        : outPath;
                    File.WriteAllText(target, output, new UTF8Encoding(false));
                    Console.Error.WriteLine("  written: " + target);
                }
            }
            return failures == 0 ? 0 : 2;
        }

        private static string Next(string[] args, ref int i, string name)
        {
            if (i + 1 >= args.Length) throw new ArgumentException("Missing value for " + name);
            return args[++i];
        }

        private static string FindDefaultModel()
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory;
            foreach (string candidate in new[]
            {
                Path.Combine(exeDir, "ocr-model.bin"),
                Path.Combine(exeDir, "models", "ocr-model.bin"),
                Path.Combine(Environment.CurrentDirectory, "ocr-model.bin"),
                Path.Combine(Environment.CurrentDirectory, "models", "ocr-model.bin")
            })
            {
                if (File.Exists(candidate)) return candidate;
            }
            return Path.Combine(exeDir, "ocr-model.bin");
        }

        private static void PrintUsage()
        {
            Console.WriteLine("OCR scanner for JPEG images (typed and handwritten text).");
            Console.WriteLine();
            Console.WriteLine("Usage: OcrScanner.exe [options] <file or folder> [more...]");
            Console.WriteLine();
            Console.WriteLine("  --json              JSON output with lines, words, confidences and boxes");
            Console.WriteLine("  --out PATH          write to a file (or a folder when scanning several files)");
            Console.WriteLine("  --address           look for a UK address and print only that");
            Console.WriteLine("  --find-address      look for a UK address as well as reading all text");
            Console.WriteLine("  --model PATH        model file (default: ocr-model.bin beside the exe)");
            Console.WriteLine("  --line-model PATH   line model for whole lines and joined-up writing");
            Console.WriteLine("                      (default: line-model.bin beside the model; used when present)");
            Console.WriteLine("  --postcodes PATH    UK postcode database (default: uk-postcodes.bin beside the model)");
            Console.WriteLine("  --binarize MODE     auto | otsu | sauvola   (sauvola suits phone photos)");
            Console.WriteLine("  --no-deskew         don't straighten tilted pages");
            Console.WriteLine("  --keep-lines        don't remove ruled lines and form borders");
            Console.WriteLine("  --auto-rotate       detect pages that are upside down or sideways (slower)");
            Console.WriteLine("  --words FILE        word list for correcting uncertain words (repeatable;");
            Console.WriteLine("                      default: english-words.txt beside the model)");
            Console.WriteLine("  --no-words          no word-list correction (codes, part numbers, names)");
            Console.WriteLine("  --save-images DIR   save the cleaned pages with detected lines (troubleshooting)");
            Console.WriteLine();
            Console.WriteLine("Supported: .jpg .jpeg (folders are searched for these)");
        }
    }
}
