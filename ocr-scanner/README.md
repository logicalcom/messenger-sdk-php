# OcrScanner — OCR for JPEG envelopes and documents, printed and handwritten (C#, .NET Framework 4.8.1)

A complete OCR scanner written from scratch in C#. **No third-party libraries or NuGet packages**:
it uses only what ships with .NET Framework 4.8.1 (`System.Drawing` to decode JPEG).
Everything else — image clean-up, layout analysis, the neural networks that read the text and the
UK address finder — is in this repository.

It is built for reading **all the text on envelopes and labels**, printed or handwritten, joined-up
writing included. An optional UK address finder checks postcodes, streets and towns against the
postcode database.

```
OcrScanner.exe envelope.jpg
OcrScanner.exe --address envelope.jpg
OcrScanner.exe --json --out results\ C:\scans\
```

## What it reads

| Input | How |
|---|---|
| Images | JPEG (scanner or phone photo); EXIF rotation is applied. Folder scans pick up `.jpg`/`.jpeg` |
| Printed text | Line model trained on the PC's printed fonts with scan/photo simulation |
| Handwriting, including joined-up | Line model (reads whole lines, not single letters) trained on real handwriting (GNHK), 103 handwriting fonts, many of them joined-up scripts, and EMNIST handwritten characters |
| UK addresses | Postcode, street and town checked against the UK postcode database (ONS/OS open data, shipped as `uk-postcodes.bin`) |

## Build

Requirements: Windows with the **.NET Framework 4.8.1 Developer Pack**, and Visual Studio 2019/2022
(or the Build Tools).

* Visual Studio: open `OcrScanner.sln`, choose **Release**, **Build Solution**.
* Command line: `msbuild OcrScanner.sln /p:Configuration=Release` (or `dotnet build -c Release`).

The scanner ends up in `src\OcrScanner.Cli\bin\Release\net481\` together with the models
(`line-model.bin`, `ocr-model.bin`), the postcode database (`uk-postcodes.bin`) and the word list,
which are copied there automatically.

## Use from the command line

```
OcrScanner.exe [options] <file or folder> [more files or folders...]

  --json              JSON output: lines, words, confidences, pixel boxes and the address found
  --out PATH          write to a file (or a folder, one file per input, when scanning several)
  --address           look for a UK address and print only that
  --find-address      look for a UK address as well as printing all text
  --model PATH        character model (default: ocr-model.bin next to the exe)
  --line-model PATH   line model (default: line-model.bin beside the character model)
  --postcodes PATH    UK postcode database for --address (default: uk-postcodes.bin beside the model)
  --binarize MODE     auto | otsu | sauvola   (sauvola suits phone photos with shadows)
  --no-deskew         don't straighten tilted images
  --keep-lines        don't remove ruled lines / form borders
  --auto-rotate       detect images that are upside down or sideways (slower on such images)
  --words FILE        extra word list (character model only; repeatable)
  --no-words          turn word-list correction off
  --save-images DIR   save the cleaned images with detected lines boxed (troubleshooting)
```

Example:

```
> OcrScanner.exe --address envelope.jpg
Scanning envelope.jpg ...
  212 ms
  page 1: OCR, confidence 81%
    address: postcode SW1A 2AA (97%), street Downing Street, town London
10 Downing Street
London
SW1A 2AA
```

Progress, timing and the address summary go to the console's error stream, the text to standard
output, so `OcrScanner.exe --address scan.jpg > address.txt` gives a clean text file.

## Use from your own code

Reference `OcrScanner.Core` (project or DLL):

```csharp
using OcrScanner;

// Create once and reuse: loading the models and postcode database takes a moment.
var scanner = new Scanner(new ScanOptions
{
    ModelPath = @"C:\OcrScanner\ocr-model.bin",  // line-model.bin beside it is picked up
    FindAddress = true,                           // optional: also look for a UK address (uk-postcodes.bin)
});

OcrDocument doc = scanner.Scan(@"C:\scans\envelope.jpg");   // or scanner.Scan(jpegBytes, "envelope")
if (doc.Error != null) Console.WriteLine("Failed: " + doc.Error);

PostalAddress a = doc.Pages[0].Address;                   // null if not looked for or no UK postcode found
if (a != null)
{
    Console.WriteLine(a.Text);                            // the address lines, joined
    Console.WriteLine($"{a.Postcode} ({a.PostcodeConfidence:P0}), {a.HouseNumber} {a.Street}, {a.Town}");
    Console.WriteLine($"overall confidence {a.Confidence:P0}, at {a.Box.X},{a.Box.Y} {a.Box.Width}x{a.Box.Height}");
}

Console.WriteLine(doc.Text);                              // all text found, line by line
string json = doc.ToJson();
```

Reuse one `Scanner` for many files. Each image is read using all CPU cores, so scan one image at
a time rather than many in parallel.

**Pixel coordinates.** To save time, large JPEGs are decoded at 1/2, 1/4 or 1/8 size (keeping the
long side at least 1,600 pixels; `ScanOptions.MinLongSide`). Boxes are in the pixels of that
decoded image; `page.ImageWidth`/`ImageHeight` give its size, so scale by
`originalWidth / page.ImageWidth` to get back to the original. Set `MinLongSide = 0` to always decode
at full size (slower).

**The first scan is slower** (about 0.3 s extra) because .NET compiles the code on first use.
Keep one `Scanner` alive in a service rather than starting `OcrScanner.exe` per envelope.

## How it works

1. **Clean-up** (`Imaging/Preprocessor.cs`) — decodes the JPEG at reduced size, inverts
   white-on-black, straightens tilted images (deskew), turns the image black-and-white (Otsu for
   scans, Sauvola for unevenly lit photos — chosen automatically), and erases ruled lines and borders.
2. **Layout** (`Layout/LineFinder.cs`) — finds blobs of ink and follows each text line from left to
   right (so wavy handwritten lines stay together). Lines are split at wide gaps, because stamps,
   return addresses and the main address often share a row.
3. **Line model** (`NeuralNet/LineNet.cs`, `Recognition/LinePageOcr.cs`) — each line is read as a
   whole by a convolutional + temporal-convolution network trained with CTC (about 430,000 weights,
   written in plain C#). Because it never has to cut the line into letters first, it reads joined-up
   writing. For every position along the line it gives the probability of every character.
4. **Address finder** (`Address/AddressMatcher.cs`) — rather than trusting the single best reading,
   it scores real UK postcodes directly against those probabilities (allowing for look-alikes such
   as O/0, I/1, S/5), then scores the streets and towns that belong to each candidate postcode
   against the lines above it. The postcode, street and town are chosen together, so a clearly read
   street and town fix a doubtful postcode character, and vice versa. If several postcodes appear
   (sender and recipient), the one in larger writing nearer the middle wins.

If `line-model.bin` is missing, the older character model (`ocr-model.bin`, reads separated
letters only) is used instead.

## Accuracy and speed

Measured on test data the model never saw.

| Test | Result |
|---|---|
| Synthetic envelopes (20, 4000×3000 JPEG, unseen handwriting fonts and printed fonts) | postcode 17/20, street 18/20, town 19/20 (no street or town wrong; the rest were left blank) |
| Real handwriting, many writers (GNHK test set, 1,500 lines) | 43.6 % character error rate (raw reading, no address check) |
| Unseen handwriting fonts, including joined-up scripts | 19.6 % character error rate |
| Unseen printed fonts | 0.7 % character error rate |
| Time per envelope (4000×3000 JPEG, 4-core 2.3 GHz Xeon, after warm-up) | median 194 ms, slowest 224 ms (same library run on .NET 8); 300–470 ms under Mono |

Character error rate = character edits needed to turn the output into the true text ÷ text length.
Addresses come out far more reliably than raw reading suggests, because postcode, street and town
must agree with each other and with the postcode database.

The GNHK lines are a hard test: many writers, phone photos, crossings-out and very varied writing.
Envelope addresses are usually neater.

## Limitations — please read

* **Very ornate joined-up writing** (calligraphy-style scripts) is still often misread. Everyday
  joined-up writing is much better, but this model was trained on synthetic and public data only;
  real envelopes from your own mail (see below) are the most effective way to improve it.
* **Confidence:** in the envelope test, 2 of the 3 wrong postcodes had `PostcodeConfidence` under
  0.5 (as did 2 correct ones); the third was a neighbouring real postcode (SE6 3ST for SE6 3SJ, street and town right) at 0.93.
  Send results with `PostcodeConfidence` under 0.5 for a human check.
* **UK only.** Addresses without a valid UK postcode are not recognised as addresses (the text is
  still returned). Northern Ireland (BT) postcodes are included; see the licence note below.
* **Characters:** English letters, digits and common punctuation. No accented letters.
* **Upside-down or sideways images** are only turned with `--auto-rotate` (re-reads the image up to
  three more times when no address is found). Phone photos are turned automatically when the camera
  recorded the orientation, which most do.
* Text smaller than ~8 pixels high (after decoding) is unreliable.

## Training with your own envelopes

The model improves most from real examples of the writing it will see. Crop single lines from
envelope photos (a whole address line, e.g. `14 Mill Lane`), and next to each image put a `.txt`
file with the same name holding exactly what is written:

```
my-lines\
  env001-line1.jpg   env001-line1.txt   ("Mrs J Smith")
  env001-line2.jpg   env001-line2.txt   ("14 Mill Lane")
  ...
```

Then fine-tune from the shipped model:

```
OcrScanner.Trainer.exe --lines --init line-model.bin --samples C:\data\my-lines --steps 5000 --lr 0.0003 --out my-line-model.bin
OcrScanner.exe --line-model my-line-model.bin --address envelope.jpg
```

Your lines are mixed in with the synthetic data (about 15 % of what the trainer sees) so the model
learns them without forgetting everything else. A few hundred lines from different writers already
help; a few thousand make a big difference.

## Re-training from scratch

Line model (what reads envelopes):

```
OcrScanner.Trainer.exe --lines --out line-model.bin --steps 60000
    [--emnist C:\data\emnist] [--gnhk C:\data\gnhk\train_data] [--gnhk-test C:\data\gnhk\test_data]
    [--samples C:\data\my-lines]
```

It uses the handwriting fonts in `training\fonts`, printed fonts installed on the machine, address
text built from `training\uk-addresses.tsv` and, when given, real handwriting from
[GNHK](https://goodnotes.com/gnhk/) and handwritten characters from
[EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) (`emnist-balanced-*` files).
It runs on any .NET Framework 4.8.1 PC, but slowly.

Faster: `training\tools\LineTrainer8` is a .NET 8 trainer (uses SIMD, much faster) that takes
its samples from `OcrScanner.Trainer.exe --emit` running alongside it:

```
OcrScanner.Trainer.exe --emit --emit-test test.bin --gnhk-test C:\data\gnhk\test_data   (once, fixed test sets)
set GEN_CMD=OcrScanner.Trainer.exe
set GEN_ARGS=--emit --threads 1 --gnhk C:\data\gnhk\train_data --emnist C:\data\emnist
set GEN_PROCS=2
dotnet LineTrainer8.dll test.bin line-model.bin 30000 24 3 0.001 [start-from.bin]
```

(Arguments: test sets, output, steps, batch size, training threads, learning rate.) The shipped
model took 30,000 steps, about 2.5 hours on 4 cores. The model is saved after every test round.

Character model (fallback only): `OcrScanner.Trainer.exe --emnist C:\data\emnist --out ocr-model.bin --epochs 10`.

The postcode database is built by `training\tools\build_postcodes.py` from ONS/OS open data.

## Project layout

```
OcrScanner.sln
models/
  line-model.bin                line model: printed and handwritten lines, joined-up included
  ocr-model.bin                 character model (fallback)
  uk-postcodes.bin              UK postcodes with their streets and towns (see uk-postcodes-LICENSE.txt)
  english-words.txt             word list (SCOWL, see english-words-LICENSE.txt)
src/OcrScanner.Core/            the library
  Scanner.cs                    entry point: Scan(path) / Scan(jpegBytes)
  OcrResults.cs                 result classes (OcrDocument, OcrPage, PostalAddress...) + JSON writer
  Imaging/                      JPEG loading, binarisation, deskew, line removal, components
  Layout/                       text line detection
  Recognition/                  line reader (LinePageOcr), character reader, word list
  NeuralNet/                    line network (LineNet), character network, trainers
  Address/                      UK postcode database and address matcher
src/OcrScanner.Cli/             OcrScanner.exe
src/OcrScanner.Trainer/         OcrScanner.Trainer.exe (synthetic lines, GNHK and EMNIST readers)
training/
  fonts/                        handwriting fonts for synthetic training lines (each with its licence)
  uk-addresses.tsv              street/town/postcode text for synthetic address lines
  tools/                        .NET 8 fast trainer, postcode database builder
```

## Credits and licences

* Real handwriting: **GNHK** — Lee, Chung & Lee, "GNHK: A Dataset for English Handwriting in the
  Wild", ICDAR 2021, GoodNotes, CC BY 4.0.
* Handwritten characters: **EMNIST** (Cohen et al., 2017, derived from NIST Special Database 19).
* Handwriting fonts in `training/fonts` are under the SIL Open Font Licence or Apache 2.0; each has
  its licence file next to it.
* UK postcodes, streets and towns: contains OS data © Crown copyright and database right, and Royal
  Mail data © Royal Mail copyright and database right, and National Statistics data © Crown
  copyright and database right, under the Open Government Licence v3.0. **Northern Ireland (BT)
  postcodes:** commercial use needs a licence from Land & Property Services — see
  `models/uk-postcodes-LICENSE.txt`.
* `english-words.txt` is from the **SCOWL** word list by Kevin Atkinson (see
  `models/english-words-LICENSE.txt`).
