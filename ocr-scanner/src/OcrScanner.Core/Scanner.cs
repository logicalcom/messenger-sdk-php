using System;
using System.Collections.Generic;
using System.IO;
using OcrScanner.Address;
using OcrScanner.Imaging;
using OcrScanner.NeuralNet;
using OcrScanner.Recognition;

namespace OcrScanner
{
    public sealed class ScanOptions
    {
        /// <summary>Path of the trained model (ocr-model.bin).</summary>
        public string ModelPath = "ocr-model.bin";

        public PreprocessOptions Preprocess = new PreprocessOptions();

        /// <summary>
        /// Word lists (one word per line) used to correct uncertain words. Empty = no correction.
        /// The default english-words.txt beside the model is used when this is null.
        /// </summary>
        public List<string> WordListPaths;

        /// <summary>
        /// Line model (line-model.bin) that reads whole lines, joined-up handwriting included. Used
        /// instead of the character model when it exists. Null = line-model.bin beside ModelPath.
        /// </summary>
        public string LineModelPath;

        /// <summary>Also look for a UK postal address (postcode, street, town). Off by default: all text is read either way.</summary>
        public bool FindAddress;

        /// <summary>UK postcode database used when <see cref="FindAddress"/> is on. Null = uk-postcodes.bin beside the model.</summary>
        public string PostcodesPath;

        /// <summary>
        /// JPEGs are decoded at reduced size (1/2, 1/4 or 1/8, which is much faster) while the long
        /// side stays at least this many pixels. 0 = always full size.
        /// </summary>
        public int MinLongSide = 1600;
    }

    /// <summary>
    /// Entry point: reads JPEG images (other formats GDI+ can open also work) and returns their text.
    ///
    /// <code>
    /// var scanner = new Scanner(new ScanOptions { ModelPath = @"models\ocr-model.bin" });
    /// OcrDocument doc = scanner.Scan(@"C:\scans\envelope.jpg");
    /// Console.WriteLine(doc.Text);
    /// </code>
    /// </summary>
    public sealed class Scanner
    {
        private readonly ScanOptions _options;
        private readonly PageOcr _ocr;
        private readonly LinePageOcr _lineOcr;

        /// <summary>True when whole lines are read with the line model.</summary>
        public bool UsesLineModel { get { return _lineOcr != null; } }
        public bool FindsAddresses { get; private set; }

        public Scanner(ScanOptions options)
        {
            _options = options ?? new ScanOptions();
            string folder = Path.GetDirectoryName(Path.GetFullPath(_options.ModelPath)) ?? ".";
            string linePath = _options.LineModelPath ?? Path.Combine(folder, "line-model.bin");
            if (LineNet.IsLineModel(_options.ModelPath)) linePath = _options.ModelPath;
            if (File.Exists(linePath))
            {
                string pcPath = _options.PostcodesPath ?? Path.Combine(folder, "uk-postcodes.bin");
                UkPostcodes postcodes = _options.FindAddress && pcPath.Length > 0 && File.Exists(pcPath) ? UkPostcodes.Load(pcPath) : null;
                FindsAddresses = postcodes != null;
                _lineOcr = new LinePageOcr(LineNet.Load(linePath), _options.Preprocess, postcodes);
                return;
            }
            if (!File.Exists(_options.ModelPath))
            {
                throw new FileNotFoundException("Model file not found: " + _options.ModelPath +
                    ". Use the trained model shipped in the models folder or train one with OcrScanner.Trainer.");
            }
            var paths = _options.WordListPaths;
            if (paths == null)
            {
                string defaultList = Path.Combine(folder, "english-words.txt");
                paths = File.Exists(defaultList) ? new List<string> { defaultList } : new List<string>();
            }
            WordList words = paths.Count > 0 ? WordList.Load(paths.ToArray()) : null;
            _ocr = new PageOcr(CharClassifier.Load(_options.ModelPath), _options.Preprocess, words);
        }

        private static readonly HashSet<string> ImageExtensions = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            ".jpg", ".jpeg", ".jpe", ".jfif"
        };

        public static bool IsSupported(string path)
        {
            string ext = Path.GetExtension(path);
            return ImageExtensions.Contains(ext);
        }

        public OcrDocument Scan(string path)
        {
            var doc = new OcrDocument { FilePath = path };
            try
            {
                ScanImage(path, doc);
            }
            catch (Exception ex)
            {
                doc.Error = ex.Message;
            }
            return doc;
        }

        /// <summary>OCR an image already in memory.</summary>
        public OcrPage ScanImage(GrayImage image, int pageNumber = 1)
        {
            return _lineOcr != null ? _lineOcr.Recognize(image, pageNumber) : _ocr.Recognize(image, pageNumber);
        }

        /// <summary>OCR a JPEG held in memory (e.g. straight from a camera or an upload).</summary>
        public OcrDocument Scan(byte[] jpeg, string name = null)
        {
            var doc = new OcrDocument { FilePath = name };
            try
            {
                var pages = ImageLoader.Load(jpeg, _options.MinLongSide);
                for (int i = 0; i < pages.Count; i++) doc.Pages.Add(ScanImage(pages[i], i + 1));
            }
            catch (Exception ex)
            {
                doc.Error = ex.Message;
            }
            return doc;
        }

        private void ScanImage(string path, OcrDocument doc)
        {
            var pages = ImageLoader.Load(File.ReadAllBytes(path), _options.MinLongSide);
            for (int i = 0; i < pages.Count; i++) doc.Pages.Add(ScanImage(pages[i], i + 1));
        }
    }
}
