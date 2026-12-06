using System;
using System.Threading.Tasks;

namespace OcrScanner.NeuralNet
{
    /// <summary>One training line: image (ink = 1) of LineNet.InputHeight x Width, and its text as class ids.</summary>
    public sealed class LineSample
    {
        public float[] Image;
        public int Width;
        public int[] Target;
        public string Text;
    }

    /// <summary>
    /// Trains a <see cref="LineNet"/> with mini-batch Adam and CTC. Lines in a batch are spread
    /// over worker threads, each with its own workspace; the gradients are then summed, clipped
    /// to a maximum norm (CTC gradients are occasionally huge) and applied.
    /// </summary>
    public sealed class LineNetTrainer
    {
        private readonly LineNet _net;
        private readonly LineNet.Workspace[] _workers;
        private readonly float[] _m, _v, _grad;
        private long _step;

        public float LearningRate = 0.001f;
        public float Dropout = 0.2f;
        public float ClipNorm = 5f;
        public double LastLoss { get; private set; }
        public int LastSkipped { get; private set; }

        public LineNetTrainer(LineNet net, int threads)
        {
            _net = net;
            _workers = new LineNet.Workspace[Math.Max(1, threads)];
            for (int i = 0; i < _workers.Length; i++) _workers[i] = net.CreateWorkspace();
            int n = net.Parameters.Length;
            _m = new float[n];
            _v = new float[n];
            _grad = new float[n];
        }

        /// <summary>
        /// One step. <paramref name="getSample"/> is called from several threads with
        /// (index in batch, worker random) and returns a sample (or null to skip).
        /// </summary>
        public void TrainBatch(int batchSize, Func<int, Random, LineSample> getSample)
        {
            int workers = _workers.Length;
            Parallel.For(0, workers, w =>
            {
                var ws = _workers[w];
                if (ws.Grad != null) Array.Clear(ws.Grad, 0, ws.Grad.Length);
                ws.LossSum = 0; ws.Count = 0; ws.Skipped = 0;
                for (int i = w; i < batchSize; i += workers)
                {
                    LineSample s = getSample(i, ws.Rng);
                    if (s == null || s.Target.Length == 0) continue;
                    _net.Accumulate(s.Image, s.Width, s.Target, ws, Dropout);
                }
            });

            Array.Clear(_grad, 0, _grad.Length);
            double loss = 0;
            int count = 0, skipped = 0;
            foreach (var ws in _workers)
            {
                if (ws.Grad == null) continue;
                float[] g = ws.Grad;
                for (int i = 0; i < _grad.Length; i++) _grad[i] += g[i];
                loss += ws.LossSum;
                count += ws.Count;
                skipped += ws.Skipped;
            }
            LastLoss = count > 0 ? loss / count : 0;
            LastSkipped = skipped;
            if (count == 0) return;

            double norm = 0;
            float scale = 1f / count;
            for (int i = 0; i < _grad.Length; i++)
            {
                _grad[i] *= scale;
                norm += (double)_grad[i] * _grad[i];
            }
            norm = Math.Sqrt(norm);
            if (norm > ClipNorm)
            {
                float c = (float)(ClipNorm / norm);
                for (int i = 0; i < _grad.Length; i++) _grad[i] *= c;
            }

            _step++;
            const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
            float lr = LearningRate * (float)(Math.Sqrt(1 - Math.Pow(b2, _step)) / (1 - Math.Pow(b1, _step)));
            float[] p = _net.Parameters;
            for (int i = 0; i < p.Length; i++)
            {
                float g = _grad[i];
                _m[i] = b1 * _m[i] + (1 - b1) * g;
                _v[i] = b2 * _v[i] + (1 - b2) * g * g;
                p[i] -= lr * _m[i] / ((float)Math.Sqrt(_v[i]) + eps);
            }
        }
    }
}
