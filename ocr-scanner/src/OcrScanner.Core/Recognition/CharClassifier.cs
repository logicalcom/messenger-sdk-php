using System.Threading;
using OcrScanner.Imaging;
using OcrScanner.NeuralNet;

namespace OcrScanner.Recognition
{
    /// <summary>A classified character: best label, its probability and the full distribution.</summary>
    public sealed class CharGuess
    {
        public char Label;
        public float Probability;
        public float[] Probabilities;
    }

    /// <summary>Thread-safe wrapper around the trained network.</summary>
    public sealed class CharClassifier
    {
        private readonly ConvNet _net;
        private readonly ThreadLocal<ConvNet.Workspace> _workspace;

        public CharClassifier(ConvNet net)
        {
            _net = net;
            _workspace = new ThreadLocal<ConvNet.Workspace>(() => _net.CreateWorkspace());
        }

        public static CharClassifier Load(string modelPath)
        {
            return new CharClassifier(ConvNet.Load(modelPath));
        }

        public string Labels { get { return _net.Labels; } }

        /// <summary>
        /// Weight applied to punctuation/symbol classes. They were learned from fonts only, so in
        /// handwriting the network over-uses them; letters and digits are preferred when close.
        /// </summary>
        public float SymbolWeight = 0.35f;

        /// <summary>Symbols whose shapes are easily produced by bits of handwritten letters.</summary>
        private const string WeakSymbols = "()[]*/!?:;+=";

        /// <summary>Classifies a tightly cropped ink image (1 = ink).</summary>
        public CharGuess Classify(float[] ink, int width, int height)
        {
            float[] input = GlyphNormalizer.Normalize(ink, width, height);
            float[] p = _net.Predict(input, _workspace.Value);
            if (SymbolWeight != 1f)
            {
                float sum = 0;
                for (int i = 0; i < p.Length; i++)
                {
                    if (WeakSymbols.IndexOf(_net.Labels[i]) >= 0) p[i] *= SymbolWeight;
                    sum += p[i];
                }
                for (int i = 0; i < p.Length; i++) p[i] /= sum;
            }
            int best = 0;
            for (int i = 1; i < p.Length; i++) if (p[i] > p[best]) best = i;
            return new CharGuess { Label = _net.Labels[best], Probability = p[best], Probabilities = p };
        }
    }
}
