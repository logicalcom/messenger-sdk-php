namespace OcrScanner.Recognition
{
    /// <summary>
    /// The characters the neural network can output.
    ///
    /// Letters follow the EMNIST "balanced" scheme: for the 15 letters whose upper and lower
    /// case look the same apart from size (C I J K L M O P S U V W X Y Z) there is only one
    /// class, labelled with the capital. The recogniser decides upper or lower case afterwards
    /// from the character's height on the line.
    ///
    /// Small marks (. , ' - and quotes) are not classified by the network; they are recognised
    /// from their size and position on the line instead.
    /// </summary>
    public static class CharacterSet
    {
        public const string Digits = "0123456789";
        public const string Upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        /// <summary>Lower-case letters with their own class (distinct shapes).</summary>
        public const string DistinctLower = "abdefghnqrt";
        /// <summary>Letters that share one class between both cases.</summary>
        public const string CaseMerged = "CIJKLMOPSUVWXYZ";
        public const string Punctuation = "!?()/&@#%$+=*:;[]";

        /// <summary>All network labels, in output order.</summary>
        public const string Labels = Digits + Upper + DistinctLower + Punctuation;

        /// <summary>Network class label for a character, or '\0' if it has none.</summary>
        public static char ToLabel(char c)
        {
            if (Labels.IndexOf(c) >= 0) return c;
            if (c >= 'a' && c <= 'z')
            {
                char up = char.ToUpperInvariant(c);
                if (CaseMerged.IndexOf(up) >= 0) return up;
            }
            return '\0';
        }

        public static bool IsCaseMerged(char label)
        {
            return CaseMerged.IndexOf(label) >= 0;
        }
    }
}
