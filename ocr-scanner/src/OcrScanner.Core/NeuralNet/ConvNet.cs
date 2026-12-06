using System;
using System.IO;
using System.Text;

namespace OcrScanner.NeuralNet
{
    /// <summary>
    /// A small convolutional neural network for classifying single 28x28 character images,
    /// written in plain C# with no external libraries.
    ///
    /// Architecture:
    ///   input 1x28x28
    ///   conv 3x3 (C1 filters, same padding) -> ReLU -> max-pool 2x2   => C1 x 14 x 14
    ///   conv 3x3 (C2 filters, same padding) -> ReLU -> max-pool 2x2   => C2 x 7 x 7
    ///   fully connected (C2*49 -> H) -> ReLU -> dropout (training only)
    ///   fully connected (H -> K) -> softmax
    ///
    /// All weights live in one flat array (<see cref="Parameters"/>) so saving, loading
    /// and the Adam optimiser are simple. Per-thread scratch memory lives in
    /// <see cref="Workspace"/>, so many threads can run the network at once.
    /// </summary>
    public sealed class ConvNet
    {
        public const int InputSize = 28;
        private const int Pooled1 = 14;
        private const int Pooled2 = 7;
        private const int Padded1 = InputSize + 2;   // 30
        private const int Padded2 = Pooled1 + 2;     // 16
        private const string Magic = "OCRNET1";

        public int C1 { get; private set; }
        public int C2 { get; private set; }
        public int Hidden { get; private set; }
        public int Classes { get; private set; }

        /// <summary>The character each output class stands for.</summary>
        public string Labels { get; private set; }

        public float[] Parameters { get; private set; }

        // Offsets into Parameters.
        private int _w1, _b1, _w2, _b2, _w3, _b3, _w4, _b4;
        private int _flat; // C2 * 49

        public ConvNet(int c1, int c2, int hidden, string labels, int seed = 12345)
        {
            Init(c1, c2, hidden, labels);
            var rng = new Random(seed);
            HeInit(rng, _w1, C1 * 9, 9);
            HeInit(rng, _w2, C2 * C1 * 9, C1 * 9);
            HeInit(rng, _w3, Hidden * _flat, _flat);
            HeInit(rng, _w4, Classes * Hidden, Hidden);
        }

        private ConvNet() { }

        private void Init(int c1, int c2, int hidden, string labels)
        {
            C1 = c1; C2 = c2; Hidden = hidden; Labels = labels; Classes = labels.Length;
            _flat = C2 * Pooled2 * Pooled2;
            int o = 0;
            _w1 = o; o += C1 * 9;
            _b1 = o; o += C1;
            _w2 = o; o += C2 * C1 * 9;
            _b2 = o; o += C2;
            _w3 = o; o += Hidden * _flat;
            _b3 = o; o += Hidden;
            _w4 = o; o += Classes * Hidden;
            _b4 = o; o += Classes;
            Parameters = new float[o];
        }

        private void HeInit(Random rng, int offset, int count, int fanIn)
        {
            double std = Math.Sqrt(2.0 / fanIn);
            for (int i = 0; i < count; i++)
            {
                // Box-Muller transform for a normal distribution.
                double u1 = 1.0 - rng.NextDouble();
                double u2 = rng.NextDouble();
                double n = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
                Parameters[offset + i] = (float)(n * std);
            }
        }

        public Workspace CreateWorkspace()
        {
            return new Workspace(this);
        }

        /// <summary>Scratch buffers for one thread: activations, and gradients when training.</summary>
        public sealed class Workspace
        {
            internal readonly float[] In;      // 1 x 30 x 30 (zero padded input)
            internal readonly float[] A1;      // C1 x 28 x 28 (after ReLU)
            internal readonly float[] P1;      // C1 x 16 x 16 (pooled, zero padded for conv2)
            internal readonly int[] P1Idx;     // C1 x 14 x 14 index into A1 of each max
            internal readonly float[] A2;      // C2 x 14 x 14 (after ReLU)
            internal readonly float[] P2;      // C2 x 7 x 7
            internal readonly int[] P2Idx;     // index into A2
            internal readonly float[] H;       // hidden (after ReLU and dropout)
            internal readonly float[] DropMask;
            internal readonly float[] Out;     // softmax output

            // Training buffers.
            internal readonly float[] Grad;
            internal readonly float[] dOut, dH, dP2, dA2, dP1, dA1;
            internal readonly Random Rng;
            public double LossSum;
            public int Correct;
            public int Count;

            internal Workspace(ConvNet net)
            {
                In = new float[Padded1 * Padded1];
                A1 = new float[net.C1 * InputSize * InputSize];
                P1 = new float[net.C1 * Padded2 * Padded2];
                P1Idx = new int[net.C1 * Pooled1 * Pooled1];
                A2 = new float[net.C2 * Pooled1 * Pooled1];
                P2 = new float[net._flat];
                P2Idx = new int[net._flat];
                H = new float[net.Hidden];
                DropMask = new float[net.Hidden];
                Out = new float[net.Classes];

                Grad = new float[net.Parameters.Length];
                dOut = new float[net.Classes];
                dH = new float[net.Hidden];
                dP2 = new float[net._flat];
                dA2 = new float[net.C2 * Pooled1 * Pooled1];
                dP1 = new float[net.C1 * Padded2 * Padded2];
                dA1 = new float[net.C1 * InputSize * InputSize];
                Rng = new Random(Guid.NewGuid().GetHashCode());
            }

            public float[] Output { get { return Out; } }

            public void ResetStats()
            {
                LossSum = 0; Correct = 0; Count = 0;
            }
        }

        /// <summary>Classify one 28x28 image (values 0..1, ink = 1). Returns class probabilities.</summary>
        public float[] Predict(float[] image, Workspace ws)
        {
            Forward(image, ws, 0f);
            var copy = new float[Classes];
            Array.Copy(ws.Out, copy, Classes);
            return copy;
        }

        private void Forward(float[] image, Workspace ws, float dropout)
        {
            float[] p = Parameters;

            // Pad input.
            Array.Clear(ws.In, 0, ws.In.Length);
            for (int y = 0; y < InputSize; y++)
            {
                Array.Copy(image, y * InputSize, ws.In, (y + 1) * Padded1 + 1, InputSize);
            }

            // conv1 + ReLU.
            for (int oc = 0; oc < C1; oc++)
            {
                int wo = _w1 + oc * 9;
                float w0 = p[wo], wa = p[wo + 1], wb = p[wo + 2],
                      wc = p[wo + 3], wd = p[wo + 4], we = p[wo + 5],
                      wf = p[wo + 6], wg = p[wo + 7], wh = p[wo + 8];
                float bias = p[_b1 + oc];
                int outBase = oc * InputSize * InputSize;
                for (int y = 0; y < InputSize; y++)
                {
                    int r0 = y * Padded1, r1 = r0 + Padded1, r2 = r1 + Padded1;
                    for (int x = 0; x < InputSize; x++)
                    {
                        float s = bias
                            + w0 * ws.In[r0 + x] + wa * ws.In[r0 + x + 1] + wb * ws.In[r0 + x + 2]
                            + wc * ws.In[r1 + x] + wd * ws.In[r1 + x + 1] + we * ws.In[r1 + x + 2]
                            + wf * ws.In[r2 + x] + wg * ws.In[r2 + x + 1] + wh * ws.In[r2 + x + 2];
                        ws.A1[outBase + y * InputSize + x] = s > 0 ? s : 0;
                    }
                }
            }

            // pool1 into padded buffer.
            Array.Clear(ws.P1, 0, ws.P1.Length);
            MaxPool(ws.A1, C1, InputSize, ws.P1, ws.P1Idx, Padded2, 1);

            // conv2 + ReLU.
            int plane2 = Pooled1 * Pooled1;
            for (int oc = 0; oc < C2; oc++)
            {
                int outBase = oc * plane2;
                float bias = p[_b2 + oc];
                for (int i = 0; i < plane2; i++) ws.A2[outBase + i] = bias;

                for (int ic = 0; ic < C1; ic++)
                {
                    int wo = _w2 + (oc * C1 + ic) * 9;
                    float w0 = p[wo], wa = p[wo + 1], wb = p[wo + 2],
                          wc = p[wo + 3], wd = p[wo + 4], we = p[wo + 5],
                          wf = p[wo + 6], wg = p[wo + 7], wh = p[wo + 8];
                    int inBase = ic * Padded2 * Padded2;
                    for (int y = 0; y < Pooled1; y++)
                    {
                        int r0 = inBase + y * Padded2, r1 = r0 + Padded2, r2 = r1 + Padded2;
                        int o = outBase + y * Pooled1;
                        for (int x = 0; x < Pooled1; x++)
                        {
                            ws.A2[o + x] +=
                                  w0 * ws.P1[r0 + x] + wa * ws.P1[r0 + x + 1] + wb * ws.P1[r0 + x + 2]
                                + wc * ws.P1[r1 + x] + wd * ws.P1[r1 + x + 1] + we * ws.P1[r1 + x + 2]
                                + wf * ws.P1[r2 + x] + wg * ws.P1[r2 + x + 1] + wh * ws.P1[r2 + x + 2];
                        }
                    }
                }
                for (int i = 0; i < plane2; i++)
                {
                    if (ws.A2[outBase + i] < 0) ws.A2[outBase + i] = 0;
                }
            }

            // pool2 (no padding).
            MaxPool(ws.A2, C2, Pooled1, ws.P2, ws.P2Idx, Pooled2, 0);

            // fc1 + ReLU + dropout.
            float keep = 1f - dropout;
            for (int h = 0; h < Hidden; h++)
            {
                int wo = _w3 + h * _flat;
                float s = p[_b3 + h];
                for (int i = 0; i < _flat; i++) s += p[wo + i] * ws.P2[i];
                if (s < 0) s = 0;
                if (dropout > 0)
                {
                    float m = ws.Rng.NextDouble() < keep ? 1f / keep : 0f;
                    ws.DropMask[h] = m;
                    s *= m;
                }
                ws.H[h] = s;
            }

            // fc2 + softmax.
            float max = float.NegativeInfinity;
            for (int k = 0; k < Classes; k++)
            {
                int wo = _w4 + k * Hidden;
                float s = p[_b4 + k];
                for (int h = 0; h < Hidden; h++) s += p[wo + h] * ws.H[h];
                ws.Out[k] = s;
                if (s > max) max = s;
            }
            float sum = 0;
            for (int k = 0; k < Classes; k++)
            {
                float e = (float)Math.Exp(ws.Out[k] - max);
                ws.Out[k] = e;
                sum += e;
            }
            for (int k = 0; k < Classes; k++) ws.Out[k] /= sum;
        }

        /// <summary>2x2 max pool of size x size planes; writes into a (size/2 + 2*pad) square output.</summary>
        private static void MaxPool(float[] src, int channels, int size, float[] dst, int[] idx, int dstStride, int pad)
        {
            int half = size / 2;
            for (int c = 0; c < channels; c++)
            {
                int sBase = c * size * size;
                int dBase = c * dstStride * dstStride;
                int iBase = c * half * half;
                for (int y = 0; y < half; y++)
                {
                    for (int x = 0; x < half; x++)
                    {
                        int a = sBase + (2 * y) * size + 2 * x;
                        int best = a;
                        if (src[a + 1] > src[best]) best = a + 1;
                        if (src[a + size] > src[best]) best = a + size;
                        if (src[a + size + 1] > src[best]) best = a + size + 1;
                        dst[dBase + (y + pad) * dstStride + x + pad] = src[best];
                        idx[iBase + y * half + x] = best;
                    }
                }
            }
        }

        /// <summary>
        /// Forward and backward pass for one training sample. Gradients are added to ws.Grad.
        /// </summary>
        public void Accumulate(float[] image, int label, Workspace ws, float dropout)
        {
            Forward(image, ws, dropout);
            float[] p = Parameters;
            float[] g = ws.Grad;

            // Stats.
            ws.LossSum += -Math.Log(Math.Max(ws.Out[label], 1e-7f));
            int arg = 0;
            for (int k = 1; k < Classes; k++) if (ws.Out[k] > ws.Out[arg]) arg = k;
            if (arg == label) ws.Correct++;
            ws.Count++;

            // Softmax + cross-entropy gradient.
            for (int k = 0; k < Classes; k++) ws.dOut[k] = ws.Out[k] - (k == label ? 1f : 0f);

            // fc2.
            Array.Clear(ws.dH, 0, Hidden);
            for (int k = 0; k < Classes; k++)
            {
                float d = ws.dOut[k];
                int wo = _w4 + k * Hidden;
                g[_b4 + k] += d;
                for (int h = 0; h < Hidden; h++)
                {
                    g[wo + h] += d * ws.H[h];
                    ws.dH[h] += d * p[wo + h];
                }
            }

            // ReLU + dropout of fc1.
            for (int h = 0; h < Hidden; h++)
            {
                if (ws.H[h] <= 0) ws.dH[h] = 0;
                else if (dropout > 0) ws.dH[h] *= ws.DropMask[h];
            }

            // fc1.
            Array.Clear(ws.dP2, 0, _flat);
            for (int h = 0; h < Hidden; h++)
            {
                float d = ws.dH[h];
                if (d == 0) continue;
                int wo = _w3 + h * _flat;
                g[_b3 + h] += d;
                for (int i = 0; i < _flat; i++)
                {
                    g[wo + i] += d * ws.P2[i];
                    ws.dP2[i] += d * p[wo + i];
                }
            }

            // Unpool2 -> dA2 (ReLU mask: pooled value > 0).
            Array.Clear(ws.dA2, 0, ws.dA2.Length);
            for (int i = 0; i < _flat; i++)
            {
                if (ws.P2[i] > 0) ws.dA2[ws.P2Idx[i]] += ws.dP2[i];
            }

            // conv2 backward.
            Array.Clear(ws.dP1, 0, ws.dP1.Length);
            int plane2 = Pooled1 * Pooled1;
            for (int oc = 0; oc < C2; oc++)
            {
                int outBase = oc * plane2;
                float bsum = 0;
                for (int i = 0; i < plane2; i++) bsum += ws.dA2[outBase + i];
                if (bsum == 0)
                {
                    // Either no gradient at all, or it cancels; check quickly for all-zero plane.
                    bool any = false;
                    for (int i = 0; i < plane2; i++) if (ws.dA2[outBase + i] != 0) { any = true; break; }
                    if (!any) continue;
                }
                g[_b2 + oc] += bsum;

                for (int ic = 0; ic < C1; ic++)
                {
                    int wo = _w2 + (oc * C1 + ic) * 9;
                    int inBase = ic * Padded2 * Padded2;
                    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0, g8 = 0;
                    float w0 = p[wo], wa = p[wo + 1], wb = p[wo + 2],
                          wc = p[wo + 3], wd = p[wo + 4], we = p[wo + 5],
                          wf = p[wo + 6], wg = p[wo + 7], wh = p[wo + 8];
                    for (int y = 0; y < Pooled1; y++)
                    {
                        int r0 = inBase + y * Padded2, r1 = r0 + Padded2, r2 = r1 + Padded2;
                        int o = outBase + y * Pooled1;
                        for (int x = 0; x < Pooled1; x++)
                        {
                            float d = ws.dA2[o + x];
                            if (d == 0) continue;
                            g0 += d * ws.P1[r0 + x]; g1 += d * ws.P1[r0 + x + 1]; g2 += d * ws.P1[r0 + x + 2];
                            g3 += d * ws.P1[r1 + x]; g4 += d * ws.P1[r1 + x + 1]; g5 += d * ws.P1[r1 + x + 2];
                            g6 += d * ws.P1[r2 + x]; g7 += d * ws.P1[r2 + x + 1]; g8 += d * ws.P1[r2 + x + 2];
                            ws.dP1[r0 + x] += d * w0; ws.dP1[r0 + x + 1] += d * wa; ws.dP1[r0 + x + 2] += d * wb;
                            ws.dP1[r1 + x] += d * wc; ws.dP1[r1 + x + 1] += d * wd; ws.dP1[r1 + x + 2] += d * we;
                            ws.dP1[r2 + x] += d * wf; ws.dP1[r2 + x + 1] += d * wg; ws.dP1[r2 + x + 2] += d * wh;
                        }
                    }
                    g[wo] += g0; g[wo + 1] += g1; g[wo + 2] += g2;
                    g[wo + 3] += g3; g[wo + 4] += g4; g[wo + 5] += g5;
                    g[wo + 6] += g6; g[wo + 7] += g7; g[wo + 8] += g8;
                }
            }

            // Unpool1 -> dA1 (ReLU mask).
            Array.Clear(ws.dA1, 0, ws.dA1.Length);
            for (int c = 0; c < C1; c++)
            {
                for (int y = 0; y < Pooled1; y++)
                {
                    for (int x = 0; x < Pooled1; x++)
                    {
                        int pi = c * Padded2 * Padded2 + (y + 1) * Padded2 + x + 1;
                        if (ws.P1[pi] > 0)
                        {
                            ws.dA1[ws.P1Idx[c * Pooled1 * Pooled1 + y * Pooled1 + x]] += ws.dP1[pi];
                        }
                    }
                }
            }

            // conv1 backward (weights only; no input gradient needed).
            for (int oc = 0; oc < C1; oc++)
            {
                int outBase = oc * InputSize * InputSize;
                int wo = _w1 + oc * 9;
                float gb = 0, g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0, g8 = 0;
                for (int y = 0; y < InputSize; y++)
                {
                    int r0 = y * Padded1, r1 = r0 + Padded1, r2 = r1 + Padded1;
                    for (int x = 0; x < InputSize; x++)
                    {
                        float d = ws.dA1[outBase + y * InputSize + x];
                        if (d == 0) continue;
                        gb += d;
                        g0 += d * ws.In[r0 + x]; g1 += d * ws.In[r0 + x + 1]; g2 += d * ws.In[r0 + x + 2];
                        g3 += d * ws.In[r1 + x]; g4 += d * ws.In[r1 + x + 1]; g5 += d * ws.In[r1 + x + 2];
                        g6 += d * ws.In[r2 + x]; g7 += d * ws.In[r2 + x + 1]; g8 += d * ws.In[r2 + x + 2];
                    }
                }
                g[_b1 + oc] += gb;
                g[wo] += g0; g[wo + 1] += g1; g[wo + 2] += g2;
                g[wo + 3] += g3; g[wo + 4] += g4; g[wo + 5] += g5;
                g[wo + 6] += g6; g[wo + 7] += g7; g[wo + 8] += g8;
            }
        }

        public void Save(string path)
        {
            using (var fs = File.Create(path))
            using (var w = new BinaryWriter(fs, Encoding.UTF8))
            {
                w.Write(Magic);
                w.Write(C1);
                w.Write(C2);
                w.Write(Hidden);
                w.Write(Labels);
                w.Write(Parameters.Length);
                foreach (float v in Parameters) w.Write(v);
            }
        }

        public static ConvNet Load(string path)
        {
            using (var fs = File.OpenRead(path))
            using (var r = new BinaryReader(fs, Encoding.UTF8))
            {
                if (r.ReadString() != Magic) throw new InvalidDataException("Not an OCR model file: " + path);
                int c1 = r.ReadInt32(), c2 = r.ReadInt32(), hidden = r.ReadInt32();
                string labels = r.ReadString();
                var net = new ConvNet();
                net.Init(c1, c2, hidden, labels);
                int n = r.ReadInt32();
                if (n != net.Parameters.Length) throw new InvalidDataException("Model parameter count mismatch.");
                for (int i = 0; i < n; i++) net.Parameters[i] = r.ReadSingle();
                return net;
            }
        }
    }
}
