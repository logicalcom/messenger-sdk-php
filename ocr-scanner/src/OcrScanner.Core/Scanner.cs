using System;
using System.Collections.Generic;
using System.IO;
using OcrScanner.Imaging;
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

        public Scanner(ScanOptions options)
        {
            _options = options ?? new ScanOptions();
            if (!File.Exists(_options.ModelPath))
            {
                throw new FileNotFoundException("Model file not found: " + _options.ModelPath +
                    ". Use the trained model shipped in the models folder or train one with OcrScanner.Trainer.");
            }
            var paths = _options.WordListPaths;
            if (paths == null)
            {
                string folder = Path.GetDirectoryName(Path.GetFullPath(_options.ModelPath));
                string defaultList = Path.Combine(folder ?? ".", "english-words.txt");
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
            return _ocr.Recognize(image, pageNumber);
        }

        private void ScanImage(string path, OcrDocument doc)
        {
            var pages = ImageLoader.Load(path);
            for (int i = 0; i < pages.Count; i++) doc.Pages.Add(_ocr.Recognize(pages[i], i + 1));
        }
    }
}
