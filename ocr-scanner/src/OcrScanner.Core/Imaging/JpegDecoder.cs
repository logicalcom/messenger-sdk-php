using System;
using System.IO;

namespace OcrScanner.Imaging
{
    /// <summary>
    /// A JPEG decoder made for OCR speed. It decodes only the brightness (Y) channel, and can
    /// shrink the picture 2, 4 or 8 times while decoding by using only the low-frequency DCT
    /// coefficients (no full-size colour image is ever built). Supports baseline and progressive
    /// Huffman JPEGs with 8-bit samples, 1 or 3 components (what cameras and scanners write),
    /// restart markers, and reads the EXIF orientation.
    ///
    /// Anything else (arithmetic coding, 12-bit, lossless, CMYK, RGB-coded JPEGs) throws
    /// <see cref="NotSupportedException"/>; callers then fall back to System.Drawing.
    /// </summary>
    public sealed class JpegDecoder
    {
        private static readonly int[] ZigZag =
        {
            0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
            12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
            58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
        };

        private sealed class Huffman
        {
            public readonly byte[] FastSym = new byte[512];
            public readonly byte[] FastLen = new byte[512];   // 0 = longer than 9 bits
            public readonly int[] MaxCode = new int[18];
            public readonly int[] ValPtr = new int[17];
            public readonly int[] MinCode = new int[17];
            public byte[] Symbols;

            public Huffman(byte[] counts, byte[] symbols)
            {
                Symbols = symbols;
                int code = 0, k = 0;
                for (int len = 1; len <= 16; len++)
                {
                    ValPtr[len] = k;
                    MinCode[len] = code;
                    for (int i = 0; i < counts[len - 1]; i++)
                    {
                        if (len <= 9)
                        {
                            int shift = 9 - len;
                            int start = code << shift;
                            for (int j = 0; j < (1 << shift); j++)
                            {
                                FastSym[start + j] = symbols[k];
                                FastLen[start + j] = (byte)len;
                            }
                        }
                        code++;
                        k++;
                    }
                    MaxCode[len] = counts[len - 1] == 0 ? -1 : code - 1;
                    code <<= 1;
                }
                MaxCode[17] = int.MaxValue;
            }
        }

        private sealed class Component
        {
            public int Id, H, V, Tq;
            public int BlocksW, BlocksH;     // blocks covering the component (rounded up to whole MCUs)
            public int UsedW, UsedH;         // blocks that contain picture
            public short[] Coefs;            // progressive: 64 per block (Y only)
            public int Pred;
            public Huffman Dc, Ac;
            public int DcTable, AcTable;
        }

        private readonly byte[] _d;
        private int _pos;
        private readonly ushort[][] _quant = new ushort[4][];
        private readonly Huffman[] _dcTables = new Huffman[4], _acTables = new Huffman[4];
        private Component[] _comps;
        private bool _progressive;
        private int _width, _height, _hmax, _vmax, _mcusX, _mcusY;
        private int _restartInterval;
        private int _adobeTransform = -1;
        private bool _jfif;

        /// <summary>EXIF orientation (1 = normal) from the file, if present.</summary>
        public int Orientation { get; private set; }

        public int Width { get { return _width; } }
        public int Height { get { return _height; } }

        // Output.
        private int _scale = 1, _n = 8;
        private GrayImage _out;
        private float[] _basis;   // _n x 8

        // Bit reader.
        private ulong _bits;
        private int _bitCount;
        private bool _hitMarker;
        private int _eobrun;

        private JpegDecoder(byte[] data)
        {
            _d = data;
            Orientation = 1;
        }

        /// <summary>Reads the picture size without decoding it.</summary>
        public static bool TryReadSize(byte[] data, out int width, out int height)
        {
            width = height = 0;
            try
            {
                var dec = new JpegDecoder(data);
                dec.ReadHeaders(true);
                width = dec._width;
                height = dec._height;
                return width > 0;
            }
            catch (Exception)
            {
                return false;
            }
        }

        /// <summary>
        /// Decodes the brightness of a JPEG, shrunk by <paramref name="scale"/> (1, 2, 4 or 8).
        /// <paramref name="orientation"/> receives the EXIF orientation (not applied here).
        /// </summary>
        public static GrayImage Decode(byte[] data, int scale, out int orientation)
        {
            if (scale != 1 && scale != 2 && scale != 4 && scale != 8) throw new ArgumentException("Scale must be 1, 2, 4 or 8.");
            var dec = new JpegDecoder(data) { _scale = scale, _n = 8 / scale };
            dec.Run();
            orientation = dec.Orientation;
            return dec._out;
        }

        private int ReadU16()
        {
            int v = (_d[_pos] << 8) | _d[_pos + 1];
            _pos += 2;
            return v;
        }

        private void Run()
        {
            ReadHeaders(false);
            if (_out == null) throw new InvalidDataException("JPEG has no image data.");
            if (_progressive) FinishProgressive();
        }

        private void ReadHeaders(bool sizeOnly)
        {
            if (_d.Length < 4 || _d[0] != 0xFF || _d[1] != 0xD8) throw new InvalidDataException("Not a JPEG file.");
            _pos = 2;
            while (_pos < _d.Length)
            {
                // Find the next marker.
                if (_d[_pos] != 0xFF) { _pos++; continue; }
                while (_pos < _d.Length && _d[_pos] == 0xFF) _pos++;
                if (_pos >= _d.Length) break;
                int marker = _d[_pos++];
                if (marker == 0xD9) return;                       // EOI
                if (marker >= 0xD0 && marker <= 0xD7) continue;   // stray RST
                if (marker == 0x01) continue;
                int len = ReadU16();
                int end = _pos + len - 2;
                if (end > _d.Length) throw new InvalidDataException("Truncated JPEG segment.");
                switch (marker)
                {
                    case 0xC0: case 0xC1: case 0xC2:
                        ReadFrame(marker == 0xC2);
                        if (sizeOnly) return;
                        break;
                    case 0xC3: case 0xC5: case 0xC6: case 0xC7: case 0xC9: case 0xCA: case 0xCB:
                    case 0xCD: case 0xCE: case 0xCF:
                        throw new NotSupportedException("JPEG coding process not supported (lossless / arithmetic / hierarchical).");
                    case 0xC4: ReadHuffman(end); break;
                    case 0xDB: ReadQuant(end); break;
                    case 0xDD: _restartInterval = ReadU16(); break;
                    case 0xDA:
                        _pos = end;
                        ReadScan(len);
                        continue;
                    case 0xE0:
                        if (len >= 7 && _d[_pos] == 'J' && _d[_pos + 1] == 'F' && _d[_pos + 2] == 'I' && _d[_pos + 3] == 'F') _jfif = true;
                        break;
                    case 0xE1: ReadExif(_pos, end); break;
                    case 0xEE:
                        if (len >= 14 && _d[_pos] == 'A' && _d[_pos + 1] == 'd' && _d[_pos + 2] == 'o' && _d[_pos + 3] == 'b' && _d[_pos + 4] == 'e')
                            _adobeTransform = _d[_pos + 11];
                        break;
                }
                _pos = end;
            }
        }

        private void ReadFrame(bool progressive)
        {
            _progressive = progressive;
            int precision = _d[_pos++];
            if (precision != 8) throw new NotSupportedException("Only 8-bit JPEGs are supported.");
            _height = ReadU16();
            _width = ReadU16();
            int nc = _d[_pos++];
            if (_height == 0) throw new NotSupportedException("JPEG height defined later (DNL) is not supported.");
            if (nc != 1 && nc != 3) throw new NotSupportedException("Only greyscale and YCbCr JPEGs are supported.");
            _comps = new Component[nc];
            for (int i = 0; i < nc; i++)
            {
                var c = new Component { Id = _d[_pos], H = _d[_pos + 1] >> 4, V = _d[_pos + 1] & 15, Tq = _d[_pos + 2] };
                if (c.H < 1 || c.H > 4 || c.V < 1 || c.V > 4 || c.Tq > 3) throw new InvalidDataException("Bad JPEG component.");
                _comps[i] = c;
                _pos += 3;
            }
            if (nc == 3)
            {
                bool rgbIds = _comps[0].Id == 'R' && _comps[1].Id == 'G' && _comps[2].Id == 'B';
                if (rgbIds || (_adobeTransform == 0 && !_jfif)) throw new NotSupportedException("RGB-coded JPEG.");
            }
            _hmax = 1; _vmax = 1;
            foreach (var c in _comps) { _hmax = Math.Max(_hmax, c.H); _vmax = Math.Max(_vmax, c.V); }
            var y = _comps[0];
            if (y.H != _hmax || y.V != _vmax) throw new NotSupportedException("Brightness channel is not at full resolution.");
            _mcusX = (_width + 8 * _hmax - 1) / (8 * _hmax);
            _mcusY = (_height + 8 * _vmax - 1) / (8 * _vmax);
            foreach (var c in _comps)
            {
                c.BlocksW = _mcusX * c.H;
                c.BlocksH = _mcusY * c.V;
                c.UsedW = (int)Math.Ceiling(Math.Ceiling(_width * (double)c.H / _hmax) / 8);
                c.UsedH = (int)Math.Ceiling(Math.Ceiling(_height * (double)c.V / _vmax) / 8);
            }
            if ((long)_width * _height > 400L * 1000 * 1000) throw new NotSupportedException("Image too large.");

            int ow = (_width + _scale - 1) / _scale, oh = (_height + _scale - 1) / _scale;
            _out = new GrayImage(ow, oh);
            if (progressive) y.Coefs = new short[y.BlocksW * y.BlocksH * 64];

            // Scaled IDCT basis: value at output pixel x of frequency u = C(u)/2 cos((2x+1) u pi / (2n)).
            _basis = new float[_n * 8];
            for (int x = 0; x < _n; x++)
                for (int u = 0; u < _n; u++)
                    _basis[x * 8 + u] = (float)((u == 0 ? Math.Sqrt(0.5) : 1.0) / 2 * Math.Cos((2 * x + 1) * u * Math.PI / (2 * _n)));
        }

        private void ReadQuant(int end)
        {
            while (_pos < end)
            {
                int pq = _d[_pos] >> 4, tq = _d[_pos] & 15;
                _pos++;
                if (tq > 3) throw new InvalidDataException("Bad quantisation table.");
                var t = new ushort[64];
                for (int i = 0; i < 64; i++)
                {
                    t[ZigZag[i]] = pq == 0 ? _d[_pos++] : (ushort)ReadU16();
                }
                _quant[tq] = t;
            }
        }

        private void ReadHuffman(int end)
        {
            while (_pos < end)
            {
                int tc = _d[_pos] >> 4, th = _d[_pos] & 15;
                _pos++;
                if (th > 3) throw new InvalidDataException("Bad Huffman table.");
                var counts = new byte[16];
                Array.Copy(_d, _pos, counts, 0, 16);
                _pos += 16;
                int total = 0;
                foreach (byte b in counts) total += b;
                var symbols = new byte[total];
                Array.Copy(_d, _pos, symbols, 0, total);
                _pos += total;
                var h = new Huffman(counts, symbols);
                if (tc == 0) _dcTables[th] = h; else _acTables[th] = h;
            }
        }

        private void ReadExif(int start, int end)
        {
            try
            {
                if (end - start < 14 || _d[start] != 'E' || _d[start + 1] != 'x' || _d[start + 2] != 'i' || _d[start + 3] != 'f') return;
                int tiff = start + 6;
                bool le = _d[tiff] == 'I';
                Func<int, int> u16 = p => le ? _d[p] | (_d[p + 1] << 8) : (_d[p] << 8) | _d[p + 1];
                Func<int, int> u32 = p => le ? _d[p] | (_d[p + 1] << 8) | (_d[p + 2] << 16) | (_d[p + 3] << 24)
                                             : (_d[p] << 24) | (_d[p + 1] << 16) | (_d[p + 2] << 8) | _d[p + 3];
                int ifd = tiff + u32(tiff + 4);
                int n = u16(ifd);
                for (int i = 0; i < n; i++)
                {
                    int e = ifd + 2 + i * 12;
                    if (e + 12 > end) break;
                    if (u16(e) == 0x0112)
                    {
                        int o = u16(e + 8);
                        if (o >= 1 && o <= 8) Orientation = o;
                    }
                }
            }
            catch (IndexOutOfRangeException) { }
        }

        // ------------------------------------------------------------------ entropy decoding

        private void ResetBits()
        {
            _bits = 0;
            _bitCount = 0;
            _hitMarker = false;
            _eobrun = 0;
        }

        private void Fill()
        {
            while (_bitCount <= 56)
            {
                int b = 0;
                if (!_hitMarker && _pos < _d.Length)
                {
                    b = _d[_pos];
                    if (b == 0xFF)
                    {
                        int next = _pos + 1 < _d.Length ? _d[_pos + 1] : 0xD9;
                        if (next == 0x00) _pos += 2;
                        else { _hitMarker = true; b = 0; }
                    }
                    else _pos++;
                }
                _bits |= (ulong)b << (56 - _bitCount);
                _bitCount += 8;
            }
        }

        private int GetBits(int n)
        {
            if (n == 0) return 0;
            if (_bitCount < n) Fill();
            int v = (int)(_bits >> (64 - n));
            _bits <<= n;
            _bitCount -= n;
            return v;
        }

        private int GetBit()
        {
            return GetBits(1);
        }

        private int Decode(Huffman h)
        {
            if (_bitCount < 16) Fill();
            int peek = (int)(_bits >> 55);
            int len = h.FastLen[peek];
            if (len != 0)
            {
                _bits <<= len;
                _bitCount -= len;
                return h.FastSym[peek];
            }
            int code = (int)(_bits >> 54);
            len = 10;
            while (len <= 16 && code > h.MaxCode[len])
            {
                len++;
                code = (int)(_bits >> (64 - len));
            }
            if (len > 16) throw new InvalidDataException("Bad Huffman code in JPEG data.");
            _bits <<= len;
            _bitCount -= len;
            return h.Symbols[h.ValPtr[len] + code - h.MinCode[len]];
        }

        private static int Extend(int v, int s)
        {
            return v < (1 << (s - 1)) ? v - (1 << s) + 1 : v;
        }

        private int Receive(int s)
        {
            return s == 0 ? 0 : Extend(GetBits(s), s);
        }

        /// <summary>At a restart marker: skip it and reset the decoder state.</summary>
        private void Restart()
        {
            // Skip to the RST marker.
            while (_pos + 1 < _d.Length && !(_d[_pos] == 0xFF && _d[_pos + 1] >= 0xD0 && _d[_pos + 1] <= 0xD7))
            {
                if (_d[_pos] == 0xFF && _d[_pos + 1] != 0 && _d[_pos + 1] != 0xFF) break; // some other marker
                _pos++;
            }
            if (_pos + 1 < _d.Length && _d[_pos] == 0xFF && _d[_pos + 1] >= 0xD0 && _d[_pos + 1] <= 0xD7) _pos += 2;
            ResetBits();
            foreach (var c in _comps) c.Pred = 0;
        }

        private void ReadScan(int len)
        {
            int start = _pos - (len - 2);
            int p = start;
            int ns = _d[p++];
            var scomps = new Component[ns];
            for (int i = 0; i < ns; i++)
            {
                int id = _d[p], tables = _d[p + 1];
                p += 2;
                Component c = null;
                foreach (var cc in _comps) if (cc.Id == id) c = cc;
                if (c == null) throw new InvalidDataException("Scan names an unknown component.");
                c.DcTable = tables >> 4;
                c.AcTable = tables & 15;
                c.Dc = _dcTables[c.DcTable];
                c.Ac = _acTables[c.AcTable];
                scomps[i] = c;
            }
            int ss = _d[p], se = _d[p + 1], ah = _d[p + 2] >> 4, al = _d[p + 2] & 15;
            if (_out == null) throw new InvalidDataException("Scan before frame header.");
            foreach (var c in _comps) c.Pred = 0;
            ResetBits();

            if (!_progressive) DecodeBaseline(scomps);
            else DecodeProgressive(scomps, ss, se, ah, al);

            // Continue after the entropy-coded data: find the next marker that isn't RST.
            while (_pos + 1 < _d.Length)
            {
                if (_d[_pos] == 0xFF && _d[_pos + 1] != 0 && !(_d[_pos + 1] >= 0xD0 && _d[_pos + 1] <= 0xD7)) break;
                _pos++;
            }
        }

        private void DecodeBaseline(Component[] scomps)
        {
            var block = new int[64];
            var y = _comps[0];
            int restartsLeft = _restartInterval;
            if (scomps.Length == 1)
            {
                // Non-interleaved: blocks in raster order over the component's used area.
                var c = scomps[0];
                for (int by = 0; by < c.UsedH; by++)
                {
                    for (int bx = 0; bx < c.UsedW; bx++)
                    {
                        if (_restartInterval > 0 && restartsLeft-- == 0) { Restart(); restartsLeft = _restartInterval - 1; }
                        bool keep = c == y;
                        DecodeBlockBaseline(c, block, keep);
                        if (keep) Output(block, _quant[c.Tq], bx, by);
                    }
                }
                return;
            }
            for (int my = 0; my < _mcusY; my++)
            {
                for (int mx = 0; mx < _mcusX; mx++)
                {
                    if (_restartInterval > 0 && restartsLeft-- == 0) { Restart(); restartsLeft = _restartInterval - 1; }
                    foreach (var c in scomps)
                    {
                        bool keep = c == y;
                        for (int v = 0; v < c.V; v++)
                        {
                            for (int h = 0; h < c.H; h++)
                            {
                                DecodeBlockBaseline(c, block, keep);
                                if (keep) Output(block, _quant[c.Tq], mx * c.H + h, my * c.V + v);
                            }
                        }
                    }
                }
            }
        }

        private void DecodeBlockBaseline(Component c, int[] block, bool keep)
        {
            if (c.Dc == null || c.Ac == null) throw new InvalidDataException("Missing Huffman table.");
            int t = Decode(c.Dc);
            int diff = t == 0 ? 0 : Receive(t);
            c.Pred += diff;
            if (keep)
            {
                Array.Clear(block, 0, 64);
                block[0] = c.Pred;
            }
            Huffman ac = c.Ac;
            for (int k = 1; k < 64; k++)
            {
                int rs = Decode(ac);
                int r = rs >> 4, s = rs & 15;
                if (s == 0)
                {
                    if (r == 15) { k += 15; continue; }
                    break;
                }
                k += r;
                if (k > 63) break;
                int v = GetBits(s);
                if (keep) block[ZigZag[k]] = Extend(v, s);
            }
        }

        private void DecodeProgressive(Component[] scomps, int ss, int se, int ah, int al)
        {
            var y = _comps[0];
            bool dc = ss == 0;
            if (!dc && scomps.Length != 1) throw new InvalidDataException("Progressive AC scans must have one component.");
            if (!dc && scomps[0] != y) return; // colour detail is not needed: skip the scan's data

            int restartsLeft = _restartInterval;
            if (scomps.Length == 1)
            {
                var c = scomps[0];
                for (int by = 0; by < c.UsedH; by++)
                {
                    for (int bx = 0; bx < c.UsedW; bx++)
                    {
                        if (_restartInterval > 0 && restartsLeft-- == 0) { Restart(); restartsLeft = _restartInterval - 1; }
                        int off = c.Coefs != null ? (by * c.BlocksW + bx) * 64 : -1;
                        if (dc) ProgressiveDc(c, off, ah, al);
                        else if (ah == 0) ProgressiveAcFirst(c, off, ss, se, al);
                        else ProgressiveAcRefine(c, off, ss, se, al);
                    }
                }
                return;
            }
            for (int my = 0; my < _mcusY; my++)
            {
                for (int mx = 0; mx < _mcusX; mx++)
                {
                    if (_restartInterval > 0 && restartsLeft-- == 0) { Restart(); restartsLeft = _restartInterval - 1; }
                    foreach (var c in scomps)
                    {
                        for (int v = 0; v < c.V; v++)
                            for (int h = 0; h < c.H; h++)
                            {
                                int off = c.Coefs != null ? ((my * c.V + v) * c.BlocksW + mx * c.H + h) * 64 : -1;
                                ProgressiveDc(c, off, ah, al);
                            }
                    }
                }
            }
        }

        private void ProgressiveDc(Component c, int off, int ah, int al)
        {
            if (ah == 0)
            {
                int t = Decode(c.Dc);
                c.Pred += t == 0 ? 0 : Receive(t);
                if (off >= 0) c.Coefs[off] = (short)(c.Pred << al);
            }
            else
            {
                int bit = GetBit();
                if (off >= 0 && bit != 0) c.Coefs[off] |= (short)(1 << al);
            }
        }

        private void ProgressiveAcFirst(Component c, int off, int ss, int se, int al)
        {
            if (_eobrun > 0) { _eobrun--; return; }
            for (int k = ss; k <= se; k++)
            {
                int rs = Decode(c.Ac);
                int r = rs >> 4, s = rs & 15;
                if (s == 0)
                {
                    if (r < 15)
                    {
                        _eobrun = (1 << r) - 1;
                        if (r > 0) _eobrun += GetBits(r);
                        break;
                    }
                    k += 15;
                    continue;
                }
                k += r;
                if (k > 63) break;
                c.Coefs[off + ZigZag[k]] = (short)(Receive(s) * (1 << al));
            }
        }

        private void ProgressiveAcRefine(Component c, int off, int ss, int se, int al)
        {
            int p1 = 1 << al, m1 = -1 << al;
            short[] co = c.Coefs;
            int k = ss;
            if (_eobrun <= 0)
            {
                for (; k <= se; )
                {
                    int rs = Decode(c.Ac);
                    int r = rs >> 4, s = rs & 15;
                    int value = 0;
                    if (s == 0)
                    {
                        if (r < 15)
                        {
                            _eobrun = (1 << r);
                            if (r > 0) _eobrun += GetBits(r);
                            break;
                        }
                    }
                    else
                    {
                        value = GetBit() != 0 ? p1 : m1;
                    }
                    while (k <= se)
                    {
                        int z = off + ZigZag[k];
                        if (co[z] != 0)
                        {
                            if (GetBit() != 0 && (co[z] & p1) == 0)
                                co[z] = (short)(co[z] >= 0 ? co[z] + p1 : co[z] + m1);
                        }
                        else
                        {
                            if (r == 0)
                            {
                                if (value != 0) co[z] = (short)value;
                                k++;
                                break;
                            }
                            r--;
                        }
                        k++;
                    }
                }
            }
            if (_eobrun > 0)
            {
                for (; k <= se; k++)
                {
                    int z = off + ZigZag[k];
                    if (co[z] != 0 && GetBit() != 0 && (co[z] & p1) == 0)
                        co[z] = (short)(co[z] >= 0 ? co[z] + p1 : co[z] + m1);
                }
                _eobrun--;
            }
        }

        private void FinishProgressive()
        {
            var y = _comps[0];
            var block = new int[64];
            for (int by = 0; by < y.UsedH; by++)
            {
                for (int bx = 0; bx < y.UsedW; bx++)
                {
                    int off = (by * y.BlocksW + bx) * 64;
                    for (int i = 0; i < 64; i++) block[i] = y.Coefs[off + i];
                    Output(block, _quant[y.Tq], bx, by);
                }
            }
            y.Coefs = null;
        }

        // ------------------------------------------------------------------ inverse DCT

        private readonly float[] _tmp = new float[64];

        /// <summary>Dequantises the n x n lowest frequencies of a block and writes n x n output pixels.</summary>
        private void Output(int[] block, ushort[] q, int bx, int by)
        {
            if (q == null) throw new InvalidDataException("Missing quantisation table.");
            int n = _n;
            int ox = bx * n, oy = by * n;
            var outImg = _out;
            if (ox >= outImg.Width || oy >= outImg.Height) return;

            if (n == 1)
            {
                Put(outImg, ox, oy, block[0] * q[0] / 8f + 128f);
                return;
            }

            // Rows: tmp[v][x] = sum_u basis[x][u] F[v][u]
            float[] b = _basis, t = _tmp;
            for (int v = 0; v < n; v++)
            {
                int row = v * 8;
                bool zero = true;
                for (int u = 0; u < n; u++) if (block[row + u] != 0) { zero = false; break; }
                if (zero)
                {
                    for (int x = 0; x < n; x++) t[v * 8 + x] = 0;
                    continue;
                }
                for (int x = 0; x < n; x++)
                {
                    float s = 0;
                    for (int u = 0; u < n; u++) s += b[x * 8 + u] * (block[row + u] * q[row + u]);
                    t[v * 8 + x] = s;
                }
            }
            // Columns.
            int w = outImg.Width, h = outImg.Height;
            byte[] data = outImg.Data;
            for (int yy = 0; yy < n; yy++)
            {
                int py = oy + yy;
                if (py >= h) break;
                for (int x = 0; x < n; x++)
                {
                    int px = ox + x;
                    if (px >= w) break;
                    float s = 0;
                    for (int v = 0; v < n; v++) s += b[yy * 8 + v] * t[v * 8 + x];
                    float val = s + 128f;
                    data[py * w + px] = val <= 0 ? (byte)0 : val >= 255 ? (byte)255 : (byte)(val + 0.5f);
                }
            }
        }

        private static void Put(GrayImage img, int x, int y, float v)
        {
            img.Data[y * img.Width + x] = v <= 0 ? (byte)0 : v >= 255 ? (byte)255 : (byte)(v + 0.5f);
        }
    }
}
