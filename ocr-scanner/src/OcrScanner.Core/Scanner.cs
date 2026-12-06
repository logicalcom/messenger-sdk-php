using System;
using System.Collections.Generic;
using System.IO;
using OcrScanner.Imaging;
using OcrScanner.Pdf;
using OcrScanner.Recognition;

namespace OcrScanner
{
    public sealed class ScanOptions
    {
        /// <summary>Path of the trained model (ocr-model.bin).</summary>
        public string ModelPath = "ocr-model.bin";

        /// <summary>OCR PDF pages even when they already contain a usable text layer.</summary>
        public bool ForceOcr;

        /// <summary>Resolution used when a PDF page must be composed from several images.</summary>
        public double PdfRenderDpi = 300;

        public PreprocessOptions Preprocess = new PreprocessOptions();

        /// <summary>
        /// Word lists (one word per line) used to correct uncertain words. Empty = no correction.
        /// The default english-words.txt beside the model is used when this is null.
        /// </summary>
        public List<string> WordListPaths;
    }

    /// <summary>
    /// Entry point: reads PDFs and images (JPEG, PNG, TIFF, BMP, GIF) and returns their text.
    ///
    /// <code>
    /// var scanner = new Scanner(new ScanOptions { ModelPath = @"models\ocr-model.bin" });
    /// OcrDocument doc = scanner.Scan(@"C:\scans\letter.pdf");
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
            ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".gif", ".tif", ".tiff"
        };

        public static bool IsSupported(string path)
        {
            string ext = Path.GetExtension(path);
            return string.Equals(ext, ".pdf", StringComparison.OrdinalIgnoreCase) || ImageExtensions.Contains(ext);
        }

        public OcrDocument Scan(string path)
        {
            var doc = new OcrDocument { FilePath = path };
            try
            {
                if (IsPdf(path)) ScanPdf(path, doc);
                else ScanImage(path, doc);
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

        private static bool IsPdf(string path)
        {
            using (var fs = File.OpenRead(path))
            {
                var head = new byte[1024];
                int n = fs.Read(head, 0, head.Length);
                for (int i = 0; i + 4 < n; i++)
                {
                    if (head[i] == '%' && head[i + 1] == 'P' && head[i + 2] == 'D' && head[i + 3] == 'F' && head[i + 4] == '-') return true;
                }
            }
            return false;
        }

        private void ScanImage(string path, OcrDocument doc)
        {
            var pages = ImageLoader.Load(path);
            for (int i = 0; i < pages.Count; i++) doc.Pages.Add(_ocr.Recognize(pages[i], i + 1));
        }

        private void ScanPdf(string path, OcrDocument doc)
        {
            var pdf = PdfDocument.Open(path);
            foreach (var page in pdf.Pages)
            {
                var content = new PdfPageContent();
                OcrPage result;
                try
                {
                    var reader = PdfPageReader.Read(page, content);
                    if (content.HasUsableText && !_options.ForceOcr)
                    {
                        result = new OcrPage { PageNumber = page.Number, Source = TextSource.PdfTextLayer, TextLayerLines = content.TextLines };
                    }
                    else
                    {
                        var warnings = new List<string>();
                        GrayImage image = reader.RenderImages(_options.PdfRenderDpi, warnings);
                        if (image == null)
                        {
                            result = new OcrPage { PageNumber = page.Number, Source = TextSource.PdfTextLayer, TextLayerLines = content.TextLines };
                            if (content.TextLines.Count == 0)
                            {
                                result.Warnings.Add(content.UnmappedGlyphs > 0
                                    ? "Page text uses a font without a Unicode map and the page has no images to OCR."
                                    : "Page has no text and no images.");
                            }
                        }
                        else
                        {
                            result = _ocr.Recognize(image, page.Number);
                        }
                        result.Warnings.AddRange(warnings);
                    }
                }
                catch (Exception ex)
                {
                    result = new OcrPage { PageNumber = page.Number, Source = TextSource.Ocr };
                    result.Warnings.Add("Page could not be read: " + ex.Message);
                }
                result.Warnings.AddRange(content.Warnings);
                doc.Pages.Add(result);
            }
        }
    }
}
