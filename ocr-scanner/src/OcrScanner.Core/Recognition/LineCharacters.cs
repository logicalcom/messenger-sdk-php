using System.Collections.Generic;
using System.Text;

namespace OcrScanner.Recognition
{
    /// <summary>The characters the line model reads, and how text maps to its classes.</summary>
    public static class LineCharacters
    {
        /// <summary>Space is a character too: it is how the model marks gaps between words.</summary>
        public const string Labels =
            " !\"#%&'()*+,-./0123456789:;=?@ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz£";

        /// <summary>
        /// Text as class ids (1-based; 0 is the CTC blank), or null if it has a character the model
        /// can't learn. Typographic quotes and dashes are folded to plain ones and runs of spaces to one.
        /// </summary>
        public static int[] ToTarget(string text)
        {
            var ids = new List<int>(text.Length);
            bool lastSpace = true;
            foreach (char raw in Normalize(text))
            {
                if (raw == ' ')
                {
                    if (lastSpace) continue;
                    lastSpace = true;
                }
                else lastSpace = false;
                int i = Labels.IndexOf(raw);
                if (i < 0) return null;
                ids.Add(i + 1);
            }
            while (ids.Count > 0 && ids[ids.Count - 1] == 1) ids.RemoveAt(ids.Count - 1);
            return ids.ToArray();
        }

        public static string Normalize(string text)
        {
            var sb = new StringBuilder(text.Length);
            foreach (char c in text)
            {
                switch (c)
                {
                    case '‘': case '’': case 'ʼ': case '`': case '´': sb.Append('\''); break;
                    case '“': case '”': sb.Append('"'); break;
                    case '–': case '—': case '−': sb.Append('-'); break;
                    case '\t': case ' ': sb.Append(' '); break;
                    case '€': sb.Append('E'); break;
                    default: sb.Append(c); break;
                }
            }
            return sb.ToString().Trim();
        }
    }
}
