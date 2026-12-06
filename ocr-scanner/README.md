# OcrScanner — OCR for PDFs and images, typed and handwritten (C#, .NET Framework 4.8.1)

A complete OCR scanner written from scratch in C#. **No third-party libraries or NuGet packages**:
it uses only what ships with .NET Framework 4.8.1 (`System.Drawing` to decode JPEG/PNG/TIFF,
`System.IO.Compression` for zlib, `System.Security.Cryptography` for encrypted PDFs).
Everything else — the PDF reader, fax decoder, image clean-up, layout analysis and the neural
network that reads the characters — is in this repository.

```
OcrScanner.exe invoice.pdf
OcrScanner.exe --json --out results\ C:\scans\
```

## What it reads

| Input | How |
|---|---|
| Digital PDFs (text you can select) | Text is read straight from the PDF — exact, no OCR needed |
| Scanned PDFs | Page images are decoded and OCR'd: JPEG (DCT), Flate/ZIP, LZW, CCITT Group 3/4 fax, RunLength, ASCII85/Hex; any colour space |
| Images | JPEG, PNG, TIFF (multi-page), BMP, GIF; phone-photo EXIF rotation is applied |
| Typed / printed text | Neural network trained on ~47 fonts + scan simulation |
| Handwriting | Same network, trained on 112,800 handwritten characters from the NIST EMNIST set |

PDF support also covers PDF 1.5+ object/cross-reference streams, damaged cross-reference tables
(rebuilt automatically), rotated pages, form XObjects, inline images, and encrypted PDFs that open
without a password (RC4, AES-128, AES-256 — the usual "no copying/printing" protection).

## Build

Requirements: Windows with the **.NET Framework 4.8.1 Developer Pack**, and Visual Studio 2019/2022
(or the Build Tools).

* Visual Studio: open `OcrScanner.sln`, choose **Release**, **Build Solution**.
* Command line: `msbuild OcrScanner.sln /p:Configuration=Release` (or `dotnet build -c Release`).

The scanner ends up in `src\OcrScanner.Cli\bin\Release\net481\` together with the trained model
(`ocr-model.bin`) and word list (`english-words.txt`), which are copied there automatically.

## Use from the command line

```
OcrScanner.exe [options] <file or folder> [more files or folders...]

  --json              JSON output: pages, lines, words, confidence and pixel boxes
  --out PATH          write to a file (or a folder, one file per input, when scanning several)
  --model PATH        model file (default: ocr-model.bin next to the exe)
  --force-ocr         OCR PDF pages even when they contain selectable text
  --binarize MODE     auto | otsu | sauvola   (sauvola suits phone photos with shadows)
  --no-deskew         don't straighten tilted pages
  --keep-lines        don't remove ruled lines / form borders
  --auto-rotate       detect pages scanned upside down or sideways (slower on such pages)
  --words FILE        extra word list for correcting uncertain words (repeatable)
  --no-words          turn word-list correction off (codes, part numbers, unusual names)
  --dpi N             resolution for PDF pages built from several images (default 300)
  --save-images DIR   save the cleaned pages with detected lines boxed (troubleshooting)
```

Progress and per-page confidence go to the console's error stream, the text to standard output, so
`OcrScanner.exe scan.pdf > scan.txt` gives a clean text file.

## Use from your own code

Reference `OcrScanner.Core` (project or DLL):

```csharp
using OcrScanner;

var scanner = new Scanner(new ScanOptions
{
    ModelPath = @"C:\OcrScanner\ocr-model.bin",   // english-words.txt beside it is picked up automatically
});

OcrDocument doc = scanner.Scan(@"C:\scans\notes.jpg");
if (doc.Error != null) Console.WriteLine("Failed: " + doc.Error);

Console.WriteLine(doc.Text);                       // whole document

foreach (OcrPage page in doc.Pages)
{
    Console.WriteLine($"Page {page.PageNumber} ({page.Source}), confidence {page.Confidence:P0}");
    foreach (OcrLine line in page.Lines)
        foreach (OcrWord word in line.Words)
            Console.WriteLine($"{word.Text}  {word.Confidence:P0}  at {word.Box.X},{word.Box.Y}");
}

string json = doc.ToJson();
```

`Scanner` is safe to reuse for many files; create it once (loading the model takes a moment).
Lines on a page are recognised in parallel on all CPU cores.

## How it works

1. **PDF** (`src/OcrScanner.Core/Pdf`) — parses the file structure, decrypts if needed, and runs each
   page's drawing instructions. If the page has a real text layer it is used directly (fonts,
   encodings and ToUnicode maps are decoded). Otherwise every image on the page is decoded and
   composited into one picture of the page, turned the way the page is displayed.
2. **Clean-up** (`Imaging/Preprocessor.cs`) — inverts white-on-black, straightens tilted pages
   (deskew), turns the page black-and-white (Otsu for scans, Sauvola for unevenly lit photos —
   chosen automatically), and erases ruled lines and form borders while keeping strokes that cross them.
3. **Layout** (`Layout/LineFinder.cs`) — finds blobs of ink, then follows each text line from left to
   right (so wavy handwritten lines stay together), attaches dots and accents, orders the lines.
4. **Characters** (`Recognition/LineRecognizer.cs`) — joins pieces of one character (i, j, ?, :, %),
   recognises punctuation from its size and position, and cuts touching characters apart where the
   network is clearly more confident about the pieces. Each character is scaled to 28×28 and read by
   the network.
5. **Network** (`NeuralNet/ConvNet.cs`) — a convolutional neural network (2 convolution layers,
   32 and 64 filters, then 256 hidden units), about 840,000 weights, written in plain C#.
6. **Context** — fixes letter/digit mix-ups (`O`/`0`, `l`/`1`, `S`/`5`) from the rest of the word,
   decides upper/lower case from character height, and checks uncertain words against a word list
   using the network's probabilities (a dictionary word replaces the reading only when the ink
   supports it almost as well).

## Accuracy (measured on test files the model never saw)

ACCURACY_TABLE

Character error rate = character edits needed to turn the output into the true text ÷ text length.
The handwriting test pages are built from real handwritten characters by many different people
(from the EMNIST test set), which is harder than one person's consistent writing.

## Limitations — please read

* **Joined-up (cursive) handwriting is the weak spot.** The scanner reads handwriting where letters
  are mostly separate (print-style writing, block capitals, forms). Fully joined cursive needs a
  different kind of model (whole-word / sequence recognition), which is a much bigger project.
* **Characters:** English letters, digits and common punctuation. No accented letters or other
  scripts in OCR (digital PDF text of any language is extracted fine).
* **PDF images in JPEG 2000 (JPX) or JBIG2** are not decoded (no built-in .NET decoder); such pages
  report a warning. PDFs that need a password to *open* are not supported.
* **Reading order** is top-to-bottom, left-to-right; multi-column layouts may interleave columns.
* **Upside-down or sideways scans** are only detected with `--auto-rotate` (off by default because it
  re-reads low-confidence pages up to three more times). Phone photos are turned automatically
  when the camera recorded the orientation, which most do.
* Text drawn as vector outlines in a PDF (no text layer and no image) can't be read.
* For best results scan at **300 DPI**; text smaller than ~8 pixels high is unreliable.

## Improving accuracy for your documents

**Your own handwriting or forms.** Collect samples of single characters (a phone photo cropped to one
character is fine), sort them into folders named after the character, and fine-tune the model:

```
my-samples\
  upper-A\   a1.png a2.jpg ...      (capital A)
  lower-a\   ...                    (small a)
  7\  #\  ...                       (digits, and symbols allowed in folder names)
  U+003F\    ...                    (any character by its Unicode code, here ?)

OcrScanner.Trainer.exe --init ocr-model.bin --samples my-samples --emnist C:\data\emnist --epochs 3 --lr 0.0003 --out my-model.bin
OcrScanner.exe --model my-model.bin scan.jpg
```

A few dozen samples per character noticeably helps for one person's writing.

**Your vocabulary.** Add names, product codes and terms (one per line) with `--words mywords.txt`,
or replace the list: `english-words.txt` is American English, so UK spellings are only kept when
read confidently — add a British list for UK documents.

## Re-training from scratch

1. Download the EMNIST dataset ("gzip" archive) from https://www.nist.gov/itl/products-and-services/emnist-dataset
   and extract the `emnist-balanced-*` files into a folder.
2. `OcrScanner.Trainer.exe --emnist C:\data\emnist --out ocr-model.bin --epochs 10`

Printed-text samples are drawn with the fonts installed on the machine, so training on Windows
uses Windows' fonts. Training takes about an hour on a 4-core PC.

## Project layout

```
OcrScanner.sln
models/
  ocr-model.bin                 trained network (EMNIST handwriting + 47 fonts)
  english-words.txt             word list (SCOWL, see english-words-LICENSE.txt)
src/OcrScanner.Core/            the library
  Scanner.cs                    entry point: Scan(path)
  OcrResults.cs                 result classes + JSON writer
  Pdf/                          PDF parser, filters, CCITT fax, fonts, encryption, page reader
  Imaging/                      image loading, binarisation, deskew, line removal, components
  Layout/                       text line detection
  Recognition/                  character set, classifier, line recogniser, word list
  NeuralNet/                    convolutional network + trainer
src/OcrScanner.Cli/             OcrScanner.exe
src/OcrScanner.Trainer/         OcrScanner.Trainer.exe (EMNIST reader, font sample generator)
```

## Credits and licences

* The model was trained on **EMNIST** (Cohen et al., 2017, derived from NIST Special Database 19,
  public NIST data) and on characters drawn with open-source fonts.
* `english-words.txt` is from the **SCOWL** word list by Kevin Atkinson (permissive licence; see
  `models/english-words-LICENSE.txt`).
