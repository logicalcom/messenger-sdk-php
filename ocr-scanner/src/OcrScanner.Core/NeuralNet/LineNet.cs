using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
#if SIMD
using System.Numerics;
#endif
using System.Text;

namespace OcrScanner.NeuralNet
{
    /// <summary>
    /// Reads a whole line (or word) of text at once, so joined-up handwriting does not have to be
    /// cut into letters first. Plain C#, no external libraries.
    ///
    /// The input is a line image <see cref="InputHeight"/> pixels high and any width (a multiple of
    /// <see cref="Downsample"/>), ink = 1, paper = 0. Convolution layers turn it into one feature
    /// column per 4 pixels; 1-D convolutions along the line give each column context from the
    /// letters around it; the last layer gives, for every column, the probability of each
    /// character or of "nothing new here" (the blank). Training uses CTC (connectionist temporal
    /// classification), which needs only the text of the line, not where each letter is.
    ///
    /// The layer list is a short text such as
    ///   "c16 p2x2 c32 p2x2 c64 p2x1 c96 p2x1 t192 t192d2 t192d4"
    /// c N   = 3x3 convolution with N filters + ReLU
    /// p HxW = max-pool
    /// t N[dD] = 1-D convolution along the line (kernel 3, dilation D) with N filters + ReLU;
    ///         the first t flattens the remaining rows into features.
    /// An output layer (1x1 convolution to the classes) is always added at the end.
    /// </summary>
    public sealed class LineNet
    {
        public const int InputHeight = 32;
        private const string Magic = "OCRLINE1";

        /// <summary>Characters the network can output; class 0 is the CTC blank, class i+1 is Labels[i].</summary>
        public string Labels { get; private set; }
        public string Spec { get; private set; }
        public float[] Parameters { get; private set; }
        public int Classes { get { return Labels.Length + 1; } }

        /// <summary>Input width per output column.</summary>
        public int Downsample { get; private set; }

        internal Layer[] Layers;

        public LineNet(string spec, string labels, int seed = 1234)
        {
            Build(spec, labels);
            var rng = new Random(seed);
            foreach (var l in Layers)
            {
                if (l.Kind != LayerKind.Conv) continue;
                int fanIn = l.InC * l.Kh * l.Kw;
                double std = Math.Sqrt(2.0 / fanIn);
                if (l.IsOutput) std = Math.Sqrt(1.0 / fanIn);
                for (int i = 0; i < l.OutC * fanIn; i++) Parameters[l.WOff + i] = (float)(Gaussian(rng) * std);
            }
        }

        private LineNet() { }

        private static double Gaussian(Random rng)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        internal enum LayerKind { Conv, Pool }

        internal sealed class Layer
        {
            public LayerKind Kind;
            public int InC, OutC, InH, OutH;
            public int Kh, Kw, Dil;
            public int Ph, Pw;
            public bool Relu;
            public bool IsOutput;
            public int WOff, BOff;
        }

        private void Build(string spec, string labels)
        {
            Spec = spec;
            Labels = labels;
            var layers = new List<Layer>();
            int c = 1, h = InputHeight, down = 1, offset = 0;
            bool flattened = false;
            foreach (string raw in spec.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries))
            {
                string tok = raw.ToLowerInvariant();
                if (tok[0] == 'c')
                {
                    if (flattened) throw new FormatException("2-D convolution after a 1-D one: " + spec);
                    int n = int.Parse(tok.Substring(1), CultureInfo.InvariantCulture);
                    layers.Add(NewConv(c, n, h, 3, 3, 1, true, ref offset));
                    c = n;
                }
                else if (tok[0] == 'p')
                {
                    string[] parts = tok.Substring(1).Split('x');
                    int ph = int.Parse(parts[0], CultureInfo.InvariantCulture), pw = int.Parse(parts[1], CultureInfo.InvariantCulture);
                    if (flattened || h % ph != 0) throw new FormatException("Bad pooling in " + spec);
                    layers.Add(new Layer { Kind = LayerKind.Pool, InC = c, OutC = c, InH = h, OutH = h / ph, Ph = ph, Pw = pw });
                    h /= ph;
                    down *= pw;
                }
                else if (tok[0] == 't')
                {
                    if (!flattened)
                    {
                        c *= h;      // rows become features: [C][H][W] is already laid out as [C*H][W]
                        h = 1;
                        flattened = true;
                    }
                    string body = tok.Substring(1);
                    int dil = 1;
                    int d = body.IndexOf('d');
                    if (d >= 0)
                    {
                        dil = int.Parse(body.Substring(d + 1), CultureInfo.InvariantCulture);
                        body = body.Substring(0, d);
                    }
                    int n = int.Parse(body, CultureInfo.InvariantCulture);
                    layers.Add(NewConv(c, n, 1, 1, 3, dil, true, ref offset));
                    c = n;
                }
                else throw new FormatException("Unknown layer '" + raw + "' in " + spec);
            }
            if (!flattened)
            {
                c *= h;
                h = 1;
            }
            var output = NewConv(c, labels.Length + 1, 1, 1, 1, 1, false, ref offset);
            output.IsOutput = true;
            layers.Add(output);
            Layers = layers.ToArray();
            Downsample = down;
            Parameters = new float[offset];
        }

        private static Layer NewConv(int inC, int outC, int h, int kh, int kw, int dil, bool relu, ref int offset)
        {
            var l = new Layer { Kind = LayerKind.Conv, InC = inC, OutC = outC, InH = h, OutH = h, Kh = kh, Kw = kw, Dil = dil, Relu = relu };
            l.WOff = offset; offset += outC * inC * kh * kw;
            l.BOff = offset; offset += outC;
            return l;
        }

        // ------------------------------------------------------------------ workspace

        public Workspace CreateWorkspace() { return new Workspace(this); }

        /// <summary>Per-thread buffers. They grow to the widest line seen.</summary>
        public sealed class Workspace
        {
            internal readonly LineNet Net;
            internal float[][] Act;     // Act[0] = input, Act[i+1] = output of layer i
            internal float[][] dAct;
            internal int[][] PoolIdx;
            internal float[][] Pad;     // zero-padded copy of each convolution's input
            internal float[] Drop;      // dropout mask on the features entering the output layer
            internal int Capacity;      // input width the buffers hold
            internal int Width;         // input width of the current line
            public float[] Grad;
            public double LossSum;
            public int Count;
            public int Skipped;
            internal readonly Random Rng = new Random(Guid.NewGuid().GetHashCode());

            /// <summary>Per column log-probabilities [t * Classes + k] after <see cref="Forward"/>.</summary>
            public float[] LogProbs = new float[0];
            public int Columns;

            internal Workspace(LineNet net) { Net = net; }

            internal void Ensure(int width, bool training)
            {
                Width = width;
                if (width <= Capacity && (!training || dAct != null)) return;
                int cap = Math.Max(width, Capacity);
                var layers = Net.Layers;
                Act = new float[layers.Length + 1][];
                PoolIdx = new int[layers.Length][];
                Pad = new float[layers.Length][];
                Act[0] = new float[InputHeight * cap];
                int w = cap;
                for (int i = 0; i < layers.Length; i++)
                {
                    var l = layers[i];
                    if (l.Kind == LayerKind.Conv)
                    {
                        Pad[i] = new float[l.InC * (l.InH + 2 * (l.Kh / 2)) * (w + 2 * l.Dil * (l.Kw / 2))];
                    }
                    if (l.Kind == LayerKind.Pool)
                    {
                        w /= l.Pw;
                        PoolIdx[i] = new int[l.OutC * l.OutH * w];
                    }
                    Act[i + 1] = new float[l.OutC * l.OutH * w];
                }
                if (training)
                {
                    dAct = new float[Act.Length][];
                    for (int i = 1; i < Act.Length; i++) dAct[i] = new float[Act[i].Length];
                    dAct[0] = null;
                    Drop = new float[Act[layers.Length - 1].Length];
                    if (Grad == null) Grad = new float[Net.Parameters.Length];
                }
                LogProbs = new float[(cap / Net.Downsample) * Net.Classes];
                Capacity = cap;
            }
        }

        // ------------------------------------------------------------------ forward / backward

        /// <summary>
        /// Runs the network on an image of <see cref="InputHeight"/> x <paramref name="width"/>
        /// (row-major, ink = 1). Afterwards <see cref="Workspace.LogProbs"/> holds
        /// <see cref="Workspace.Columns"/> rows of class log-probabilities.
        /// </summary>
        public void Forward(float[] image, int width, Workspace ws, float dropout = 0f)
        {
            if (width % Downsample != 0) throw new ArgumentException("Width must be a multiple of " + Downsample);
            ws.Ensure(width, dropout > 0 || ws.dAct != null);
            Array.Copy(image, ws.Act[0], InputHeight * width);
            int w = width;
            for (int i = 0; i < Layers.Length; i++)
            {
                var l = Layers[i];
                float[] input = ws.Act[i];
                if (l.IsOutput && dropout > 0)
                {
                    int n = l.InC * w;
                    float keep = 1f / (1f - dropout);
                    float[] mask = ws.Drop;
                    for (int j = 0; j < n; j++)
                    {
                        mask[j] = ws.Rng.NextDouble() < dropout ? 0f : keep;
                        input[j] *= mask[j];
                    }
                }
                if (l.Kind == LayerKind.Conv) ConvForward(l, input, w, ws.Act[i + 1], ws.Pad[i]);
                else
                {
                    PoolForward(l, input, w, ws.Act[i + 1], ws.PoolIdx[i]);
                    w /= l.Pw;
                }
            }

            // log-softmax per column; the output layer is laid out [class][column].
            int T = w, K = Classes;
            ws.Columns = T;
            float[] logits = ws.Act[Layers.Length];
            float[] lp = ws.LogProbs;
            for (int t = 0; t < T; t++)
            {
                float max = float.NegativeInfinity;
                for (int k = 0; k < K; k++) if (logits[k * T + t] > max) max = logits[k * T + t];
                double sum = 0;
                for (int k = 0; k < K; k++) sum += Math.Exp(logits[k * T + t] - max);
                float log = max + (float)Math.Log(sum);
                for (int k = 0; k < K; k++) lp[t * K + k] = logits[k * T + t] - log;
            }
        }

        /// <summary>
        /// Forward + CTC loss + backward for one training line; adds the gradient to ws.Grad.
        /// Returns false (and learns nothing) if the line is too narrow for its text.
        /// </summary>
        public bool Accumulate(float[] image, int width, int[] target, Workspace ws, float dropout)
        {
            ws.Ensure(width, true);
            Forward(image, width, ws, dropout);
            int T = ws.Columns, K = Classes;
            float[] gradOut = ws.dAct[Layers.Length];
            double loss = Ctc.LossAndGradient(ws.LogProbs, T, K, target, gradOut);
            if (double.IsInfinity(loss) || double.IsNaN(loss))
            {
                ws.Skipped++;
                return false;
            }
            ws.LossSum += loss;
            ws.Count++;

            int w = T;
            for (int i = Layers.Length - 1; i >= 0; i--)
            {
                var l = Layers[i];
                float[] dIn = i == 0 ? null : ws.dAct[i];
                if (l.Kind == LayerKind.Conv)
                {
                    ConvBackward(l, ws.Act[i], w, ws.Act[i + 1], ws.dAct[i + 1], dIn, ws.Grad);
                    if (l.IsOutput && dropout > 0 && dIn != null)
                    {
                        float[] mask = ws.Drop;
                        int n = l.InC * w;
                        for (int j = 0; j < n; j++) dIn[j] *= mask[j];
                    }
                }
                else
                {
                    int inW = w * l.Pw;
                    if (dIn != null) PoolBackward(l, ws.dAct[i + 1], w, dIn, inW, ws.PoolIdx[i]);
                    w = inW;
                }
            }
            return true;
        }

        private void ConvForward(Layer l, float[] input, int W, float[] output, float[] pad)
        {
            float[] p = Parameters;
            int H = l.InH, Kh = l.Kh, Kw = l.Kw, dil = l.Dil, K = Kh * Kw;
            int padH = Kh / 2, padW = dil * (Kw / 2);
            int Hp = H + 2 * padH, Wp = W + 2 * padW, planeP = Hp * Wp, plane = H * W;

            // Copy the input into a zero-padded buffer so the inner loops need no edge checks.
            Array.Clear(pad, 0, l.InC * planeP);
            for (int ci = 0; ci < l.InC; ci++)
                for (int y = 0; y < H; y++)
                    Array.Copy(input, ci * plane + y * W, pad, ci * planeP + (y + padH) * Wp + padW, W);

#if SIMD
            int N = Vector<float>.Count;
            bool fast = Vector.IsHardwareAccelerated;
#endif
            for (int co = 0; co < l.OutC; co++)
            {
                int wbase = l.WOff + co * l.InC * K;
                float bias = p[l.BOff + co];
                for (int y = 0; y < H; y++)
                {
                    int orow = co * plane + y * W;
                    int x = 0;
#if SIMD
                    if (fast)
                    {
                        // Each output vector is accumulated in a register over all inputs and taps.
                        for (; x <= W - N; x += N)
                        {
                            var acc = new Vector<float>(bias);
                            for (int ci = 0; ci < l.InC; ci++)
                            {
                                int pb = ci * planeP + y * Wp + x;
                                int wb = wbase + ci * K;
                                for (int ky = 0; ky < Kh; ky++)
                                {
                                    int rb = pb + ky * Wp;
                                    int wr = wb + ky * Kw;
                                    for (int kx = 0; kx < Kw; kx++)
                                        acc += new Vector<float>(p[wr + kx]) * new Vector<float>(pad, rb + kx * dil);
                                }
                            }
                            if (l.Relu) acc = Vector.Max(acc, Vector<float>.Zero);
                            acc.CopyTo(output, orow + x);
                        }
                    }
#else
                    // Four outputs at a time: each weight is loaded once for four pixels.
                    for (; x <= W - 4; x += 4)
                    {
                        float a0 = bias, a1 = bias, a2 = bias, a3 = bias;
                        for (int ci = 0; ci < l.InC; ci++)
                        {
                            int pb = ci * planeP + y * Wp + x;
                            int wb = wbase + ci * K;
                            for (int ky = 0; ky < Kh; ky++)
                            {
                                int rb = pb + ky * Wp;
                                int wr = wb + ky * Kw;
                                for (int kx = 0; kx < Kw; kx++)
                                {
                                    float wv = p[wr + kx];
                                    int q = rb + kx * dil;
                                    a0 += wv * pad[q];
                                    a1 += wv * pad[q + 1];
                                    a2 += wv * pad[q + 2];
                                    a3 += wv * pad[q + 3];
                                }
                            }
                        }
                        if (l.Relu)
                        {
                            if (a0 < 0f) a0 = 0f;
                            if (a1 < 0f) a1 = 0f;
                            if (a2 < 0f) a2 = 0f;
                            if (a3 < 0f) a3 = 0f;
                        }
                        output[orow + x] = a0;
                        output[orow + x + 1] = a1;
                        output[orow + x + 2] = a2;
                        output[orow + x + 3] = a3;
                    }
#endif
                    for (; x < W; x++)
                    {
                        float acc = bias;
                        for (int ci = 0; ci < l.InC; ci++)
                        {
                            int pb = ci * planeP + y * Wp + x;
                            int wb = wbase + ci * K;
                            for (int ky = 0; ky < Kh; ky++)
                                for (int kx = 0; kx < Kw; kx++)
                                    acc += p[wb + ky * Kw + kx] * pad[pb + ky * Wp + kx * dil];
                        }
                        output[orow + x] = l.Relu && acc < 0f ? 0f : acc;
                    }
                }
            }
        }

        private void ConvBackward(Layer l, float[] input, int W, float[] output, float[] dOut, float[] dIn, float[] grad)
        {
            float[] p = Parameters;
            int H = l.InH;
            int padH = l.Kh / 2, padW = l.Dil * (l.Kw / 2);
            int plane = H * W;
            if (dIn != null) Array.Clear(dIn, 0, l.InC * plane);
            for (int co = 0; co < l.OutC; co++)
            {
                int ob = co * plane;
                if (l.Relu)
                {
                    for (int i = ob; i < ob + plane; i++) if (output[i] <= 0f) dOut[i] = 0f;
                }
                double gb = 0;
                for (int i = ob; i < ob + plane; i++) gb += dOut[i];
                grad[l.BOff + co] += (float)gb;

                for (int ci = 0; ci < l.InC; ci++)
                {
                    int ibase = ci * plane;
                    for (int ky = 0; ky < l.Kh; ky++)
                    {
                        int dy = ky - padH;
                        for (int kx = 0; kx < l.Kw; kx++)
                        {
                            int widx = l.WOff + ((co * l.InC + ci) * l.Kh + ky) * l.Kw + kx;
                            float wgt = p[widx];
                            int dx = kx * l.Dil - padW;
                            int x0 = Math.Max(0, -dx), x1 = Math.Min(W, W - dx);
                            float gw = 0f;
                            for (int y = 0; y < H; y++)
                            {
                                int iy = y + dy;
                                if (iy < 0 || iy >= H) continue;
                                int orow = ob + y * W + x0;
                                int irow = ibase + iy * W + dx + x0;
                                gw += Simd.Dot(dOut, orow, input, irow, x1 - x0);
                                if (dIn != null) Simd.Axpy(dIn, irow, dOut, orow, x1 - x0, wgt);
                            }
                            grad[widx] += gw;
                        }
                    }
                }
            }
        }

        private static void PoolForward(Layer l, float[] input, int inW, float[] output, int[] idx)
        {
            int outW = inW / l.Pw, inH = l.InH, outH = l.OutH;
            for (int c = 0; c < l.InC; c++)
            {
                for (int y = 0; y < outH; y++)
                {
                    for (int x = 0; x < outW; x++)
                    {
                        int best = -1;
                        float bv = float.NegativeInfinity;
                        for (int py = 0; py < l.Ph; py++)
                        {
                            int row = (c * inH + y * l.Ph + py) * inW + x * l.Pw;
                            for (int px = 0; px < l.Pw; px++)
                            {
                                if (input[row + px] > bv) { bv = input[row + px]; best = row + px; }
                            }
                        }
                        int o = (c * outH + y) * outW + x;
                        output[o] = bv;
                        idx[o] = best;
                    }
                }
            }
        }

        private static void PoolBackward(Layer l, float[] dOut, int outW, float[] dIn, int inW, int[] idx)
        {
            Array.Clear(dIn, 0, l.InC * l.InH * inW);
            int n = l.OutC * l.OutH * outW;
            for (int o = 0; o < n; o++) dIn[idx[o]] += dOut[o];
        }

        // ------------------------------------------------------------------ decoding

        /// <summary>Best-path decoding of the last <see cref="Forward"/>.</summary>
        public LineDecoding Decode(Workspace ws)
        {
            int T = ws.Columns, K = Classes;
            float[] lp = ws.LogProbs;
            var result = new LineDecoding { Columns = T, ColumnWidth = Downsample };
            var sb = new StringBuilder();
            int prev = 0;
            for (int t = 0; t < T; t++)
            {
                int arg = 0;
                float best = lp[t * K];
                for (int k = 1; k < K; k++) if (lp[t * K + k] > best) { best = lp[t * K + k]; arg = k; }
                if (arg != 0 && arg != prev)
                {
                    sb.Append(Labels[arg - 1]);
                    result.Confidences.Add((float)Math.Exp(best));
                    result.StartColumns.Add(t);
                    result.EndColumns.Add(t);
                }
                else if (arg != 0 && arg == prev && result.EndColumns.Count > 0)
                {
                    result.EndColumns[result.EndColumns.Count - 1] = t;
                    float p = (float)Math.Exp(best);
                    int last = result.Confidences.Count - 1;
                    if (p > result.Confidences[last]) result.Confidences[last] = p;
                }
                prev = arg;
            }
            result.Text = sb.ToString();
            return result;
        }

        // ------------------------------------------------------------------ save / load

        public void Save(string path)
        {
            string tmp = path + ".tmp";
            using (var fs = File.Create(tmp))
            using (var bw = new BinaryWriter(fs, Encoding.UTF8))
            {
                bw.Write(Encoding.ASCII.GetBytes(Magic));
                bw.Write(Spec);
                bw.Write(Labels);
                bw.Write(Parameters.Length);
                foreach (float v in Parameters) bw.Write(v);
            }
            if (File.Exists(path)) File.Delete(path);
            File.Move(tmp, path);
        }

        public static bool IsLineModel(string path)
        {
            using (var fs = File.OpenRead(path))
            {
                var head = new byte[Magic.Length];
                return fs.Read(head, 0, head.Length) == head.Length && Encoding.ASCII.GetString(head) == Magic;
            }
        }

        public static LineNet Load(string path)
        {
            using (var fs = File.OpenRead(path))
            using (var br = new BinaryReader(fs, Encoding.UTF8))
            {
                string magic = Encoding.ASCII.GetString(br.ReadBytes(Magic.Length));
                if (magic != Magic) throw new InvalidDataException("Not a line model: " + path);
                var net = new LineNet();
                string spec = br.ReadString();
                string labels = br.ReadString();
                net.Build(spec, labels);
                int n = br.ReadInt32();
                if (n != net.Parameters.Length) throw new InvalidDataException("Model file does not match its layer list.");
                for (int i = 0; i < n; i++) net.Parameters[i] = br.ReadSingle();
                return net;
            }
        }
    }

    /// <summary>Text read from one line, with where (in network columns) each character was seen.</summary>
    public sealed class LineDecoding
    {
        public string Text = "";
        public List<float> Confidences = new List<float>();
        public List<int> StartColumns = new List<int>();
        public List<int> EndColumns = new List<int>();
        public int Columns;
        public int ColumnWidth;
    }

    /// <summary>
    /// Vector helpers. Plain unrolled loops by default. Compiled with SIMD defined (and
    /// System.Numerics.Vector available, as on .NET 8, used for training) they use the CPU's
    /// vector registers instead.
    /// </summary>
    internal static class Simd
    {
#if SIMD
        private static readonly bool Fast = Vector.IsHardwareAccelerated;
        private static readonly int N = Vector<float>.Count;
#endif

        /// <summary>dst[d..d+n) += a * src[s..s+n)</summary>
        public static void Axpy(float[] dst, int d, float[] src, int s, int n, float a)
        {
            int i = 0;
#if SIMD
            if (Fast && n >= N)
            {
                var va = new Vector<float>(a);
                for (; i <= n - N; i += N)
                {
                    var r = new Vector<float>(dst, d + i) + va * new Vector<float>(src, s + i);
                    r.CopyTo(dst, d + i);
                }
            }
#endif
#if !SIMD
            for (; i <= n - 4; i += 4)
            {
                dst[d + i] += a * src[s + i];
                dst[d + i + 1] += a * src[s + i + 1];
                dst[d + i + 2] += a * src[s + i + 2];
                dst[d + i + 3] += a * src[s + i + 3];
            }
#endif
            for (; i < n; i++) dst[d + i] += a * src[s + i];
        }

        /// <summary>sum of a[ai..ai+n) * b[bi..bi+n)</summary>
        public static float Dot(float[] a, int ai, float[] b, int bi, int n)
        {
            int i = 0;
            float sum = 0f;
#if SIMD
            if (Fast && n >= N)
            {
                var acc = Vector<float>.Zero;
                for (; i <= n - N; i += N) acc += new Vector<float>(a, ai + i) * new Vector<float>(b, bi + i);
                sum = Vector.Dot(acc, Vector<float>.One);
            }
#else
            float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
            for (; i <= n - 4; i += 4)
            {
                s0 += a[ai + i] * b[bi + i];
                s1 += a[ai + i + 1] * b[bi + i + 1];
                s2 += a[ai + i + 2] * b[bi + i + 2];
                s3 += a[ai + i + 3] * b[bi + i + 3];
            }
            sum = (s0 + s1) + (s2 + s3);
#endif
            for (; i < n; i++) sum += a[ai + i] * b[bi + i];
            return sum;
        }
    }

    /// <summary>Connectionist temporal classification loss (Graves et al., 2006), in log space.</summary>
    public static class Ctc
    {
        private static double LogAdd(double a, double b)
        {
            if (double.IsNegativeInfinity(a)) return b;
            if (double.IsNegativeInfinity(b)) return a;
            return a > b ? a + Math.Log(1 + Math.Exp(b - a)) : b + Math.Log(1 + Math.Exp(a - b));
        }

        /// <summary>
        /// Log-probability that columns [t0, t1) of a line say exactly <paramref name="target"/>
        /// (class ids), summed over all the ways CTC can spread it over the columns. Used to
        /// compare candidate readings (e.g. postcodes from a list) against the ink.
        /// </summary>
        public static double LogProb(float[] lp, int K, int t0, int t1, int[] target)
        {
            int T = t1 - t0, L = target.Length, S = 2 * L + 1;
            if (T <= 0) return L == 0 ? 0 : double.NegativeInfinity;
            var prev = new double[S];
            var cur = new double[S];
            for (int s = 0; s < S; s++) prev[s] = double.NegativeInfinity;
            prev[0] = lp[t0 * K];
            if (S > 1) prev[1] = lp[t0 * K + target[0]];
            for (int t = 1; t < T; t++)
            {
                int row = (t0 + t) * K;
                // Only states that can still finish in time matter.
                int sMin = Math.Max(0, S - 2 * (T - t) - 1);
                for (int s = 0; s < S; s++)
                {
                    if (s < sMin) { cur[s] = double.NegativeInfinity; continue; }
                    int k = (s & 1) == 0 ? 0 : target[s >> 1];
                    double a = prev[s];
                    if (s > 0) a = LogAdd(a, prev[s - 1]);
                    if (s > 1 && k != 0 && k != target[(s >> 1) - 1]) a = LogAdd(a, prev[s - 2]);
                    cur[s] = double.IsNegativeInfinity(a) ? a : a + lp[row + k];
                }
                var tmp = prev; prev = cur; cur = tmp;
            }
            double r = prev[S - 1];
            if (S > 1) r = LogAdd(r, prev[S - 2]);
            return r;
        }

        /// <summary>
        /// Negative log-likelihood of <paramref name="target"/> (class ids, no blanks) given per
        /// column log-probabilities <paramref name="lp"/> [t*K+k]. Writes the gradient with respect
        /// to the logits into <paramref name="grad"/>, laid out [k*T+t]. Returns +infinity if the
        /// target cannot fit in T columns.
        /// </summary>
        public static double LossAndGradient(float[] lp, int T, int K, int[] target, float[] grad)
        {
            int L = target.Length;
            int S = 2 * L + 1;
            var ext = new int[S];
            for (int s = 0; s < S; s++) ext[s] = (s & 1) == 0 ? 0 : target[s >> 1];

            double NegInf = double.NegativeInfinity;
            var alpha = new double[T * S];
            var beta = new double[T * S];
            for (int i = 0; i < alpha.Length; i++) { alpha[i] = NegInf; beta[i] = NegInf; }

            alpha[0] = lp[0 * K + 0];
            if (S > 1) alpha[1] = lp[ext[1]];
            for (int t = 1; t < T; t++)
            {
                int row = t * S, prow = (t - 1) * S;
                for (int s = 0; s < S; s++)
                {
                    double a = alpha[prow + s];
                    if (s > 0) a = LogAdd(a, alpha[prow + s - 1]);
                    if (s > 1 && ext[s] != 0 && ext[s] != ext[s - 2]) a = LogAdd(a, alpha[prow + s - 2]);
                    if (!double.IsNegativeInfinity(a)) a += lp[t * K + ext[s]];
                    alpha[row + s] = a;
                }
            }

            // beta excludes the emission at t, so alpha*beta is the probability of all paths through (t, s).
            int last = (T - 1) * S;
            beta[last + S - 1] = 0;
            if (S > 1) beta[last + S - 2] = 0;
            for (int t = T - 2; t >= 0; t--)
            {
                int row = t * S, nrow = (t + 1) * S;
                for (int s = 0; s < S; s++)
                {
                    double b = beta[nrow + s] + lp[(t + 1) * K + ext[s]];
                    if (s + 1 < S) b = LogAdd(b, beta[nrow + s + 1] + lp[(t + 1) * K + ext[s + 1]]);
                    if (s + 2 < S && ext[s + 2] != 0 && ext[s + 2] != ext[s]) b = LogAdd(b, beta[nrow + s + 2] + lp[(t + 1) * K + ext[s + 2]]);
                    beta[row + s] = b;
                }
            }

            double logP = alpha[last + S - 1];
            if (S > 1) logP = LogAdd(logP, alpha[last + S - 2]);
            if (double.IsNegativeInfinity(logP) || double.IsNaN(logP)) return double.PositiveInfinity;

            var occ = new double[K];
            for (int t = 0; t < T; t++)
            {
                for (int k = 0; k < K; k++) occ[k] = NegInf;
                int row = t * S;
                for (int s = 0; s < S; s++)
                {
                    double v = alpha[row + s] + beta[row + s];
                    if (!double.IsNegativeInfinity(v)) occ[ext[s]] = LogAdd(occ[ext[s]], v);
                }
                for (int k = 0; k < K; k++)
                {
                    double y = Math.Exp(lp[t * K + k]);
                    double o = double.IsNegativeInfinity(occ[k]) ? 0 : Math.Exp(occ[k] - logP);
                    grad[k * T + t] = (float)(y - o);
                }
            }
            return -logP;
        }
    }
}
