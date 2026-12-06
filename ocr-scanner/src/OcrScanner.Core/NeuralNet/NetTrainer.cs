using System;
using System.Threading.Tasks;

namespace OcrScanner.NeuralNet
{
    /// <summary>
    /// Trains a <see cref="ConvNet"/> with mini-batch Adam. Each mini-batch is split across
    /// worker threads; each thread accumulates gradients in its own workspace, then the
    /// gradients are summed and one Adam step is taken.
    /// </summary>
    public sealed class NetTrainer
    {
        private readonly ConvNet _net;
        private readonly ConvNet.Workspace[] _workers;
        private readonly float[] _m;
        private readonly float[] _v;
        private readonly float[] _grad;
        private long _step;

        public float LearningRate { get; set; }
        public float Dropout { get; set; }
        public float WeightDecay { get; set; }

        private const float Beta1 = 0.9f;
        private const float Beta2 = 0.999f;
        private const float Epsilon = 1e-8f;

        public NetTrainer(ConvNet net, int threads)
        {
            _net = net;
            _workers = new ConvNet.Workspace[Math.Max(1, threads)];
            for (int i = 0; i < _workers.Length; i++) _workers[i] = net.CreateWorkspace();
            int n = net.Parameters.Length;
            _m = new float[n];
            _v = new float[n];
            _grad = new float[n];
            LearningRate = 0.001f;
            Dropout = 0.3f;
            WeightDecay = 0f;
        }

        public double LastLoss { get; private set; }
        public double LastAccuracy { get; private set; }

        /// <summary>
        /// Train on one batch. <paramref name="getSample"/> is called (from several threads) with
        /// (index in batch, worker random) and must fill the image buffer and return the label.
        /// </summary>
        public void TrainBatch(int batchSize, Func<int, Random, float[], int> getSample)
        {
            int workers = _workers.Length;
            Parallel.For(0, workers, w =>
            {
                var ws = _workers[w];
                Array.Clear(ws.Grad, 0, ws.Grad.Length);
                ws.ResetStats();
                var image = new float[ConvNet.InputSize * ConvNet.InputSize];
                for (int i = w; i < batchSize; i += workers)
                {
                    int label = getSample(i, ws.Rng, image);
                    _net.Accumulate(image, label, ws, Dropout);
                }
            });

            // Sum gradients.
            Array.Clear(_grad, 0, _grad.Length);
            double loss = 0;
            int correct = 0, count = 0;
            foreach (var ws in _workers)
            {
                float[] g = ws.Grad;
                for (int i = 0; i < _grad.Length; i++) _grad[i] += g[i];
                loss += ws.LossSum;
                correct += ws.Correct;
                count += ws.Count;
            }
            LastLoss = count > 0 ? loss / count : 0;
            LastAccuracy = count > 0 ? (double)correct / count : 0;

            // Adam step.
            _step++;
            float[] p = _net.Parameters;
            float scale = 1f / batchSize;
            double bc1 = 1 - Math.Pow(Beta1, _step);
            double bc2 = 1 - Math.Pow(Beta2, _step);
            float lr = (float)(LearningRate * Math.Sqrt(bc2) / bc1);
            for (int i = 0; i < p.Length; i++)
            {
                float g = _grad[i] * scale + WeightDecay * p[i];
                _m[i] = Beta1 * _m[i] + (1 - Beta1) * g;
                _v[i] = Beta2 * _v[i] + (1 - Beta2) * g * g;
                p[i] -= lr * _m[i] / ((float)Math.Sqrt(_v[i]) + Epsilon);
            }
        }
    }
}
