using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace OcrScanner.Pdf
{
    // PDF object model. PDF values map onto .NET types like this:
    //   null -> null, boolean -> bool, number -> double, name -> PdfName, string -> PdfString,
    //   array -> PdfArray, dictionary -> PdfDictionary, stream -> PdfStream,
    //   indirect reference -> PdfRef, content-stream operator -> PdfOperator.

    public sealed class PdfName : IEquatable<PdfName>
    {
        public readonly string Value;
        public PdfName(string value) { Value = value; }
        public bool Equals(PdfName other) { return other != null && other.Value == Value; }
        public override bool Equals(object obj) { return Equals(obj as PdfName); }
        public override int GetHashCode() { return Value.GetHashCode(); }
        public override string ToString() { return "/" + Value; }
    }

    public sealed class PdfString
    {
        public byte[] Bytes;
        public PdfString(byte[] bytes) { Bytes = bytes; }

        /// <summary>Text string decoding: UTF-16BE with BOM, UTF-8 with BOM, otherwise PDFDocEncoding (~Latin-1).</summary>
        public string ToText()
        {
            if (Bytes.Length >= 2 && Bytes[0] == 0xFE && Bytes[1] == 0xFF)
                return Encoding.BigEndianUnicode.GetString(Bytes, 2, Bytes.Length - 2);
            if (Bytes.Length >= 3 && Bytes[0] == 0xEF && Bytes[1] == 0xBB && Bytes[2] == 0xBF)
                return Encoding.UTF8.GetString(Bytes, 3, Bytes.Length - 3);
            var sb = new StringBuilder(Bytes.Length);
            foreach (byte b in Bytes) sb.Append((char)b);
            return sb.ToString();
        }

        public override string ToString() { return ToText(); }
    }

    public sealed class PdfRef : IEquatable<PdfRef>
    {
        public readonly int Number;
        public readonly int Generation;
        public PdfRef(int number, int generation) { Number = number; Generation = generation; }
        public bool Equals(PdfRef other) { return other != null && other.Number == Number && other.Generation == Generation; }
        public override bool Equals(object obj) { return Equals(obj as PdfRef); }
        public override int GetHashCode() { return Number * 31 + Generation; }
        public override string ToString() { return Number + " " + Generation + " R"; }
    }

    public sealed class PdfOperator
    {
        public readonly string Name;
        public PdfOperator(string name) { Name = name; }
        public override string ToString() { return Name; }
    }

    public sealed class PdfArray : List<object>
    {
    }

    public sealed class PdfDictionary : Dictionary<string, object>
    {
        public object Get(string key)
        {
            object v;
            return TryGetValue(key, out v) ? v : null;
        }
    }

    public sealed class PdfStream
    {
        public readonly PdfDictionary Dictionary;
        public byte[] RawData;
        /// <summary>Object number the stream was read from (needed for decryption), or -1.</summary>
        public int ObjectNumber = -1;
        public int Generation;

        public PdfStream(PdfDictionary dictionary, byte[] rawData)
        {
            Dictionary = dictionary;
            RawData = rawData;
        }
    }

    /// <summary>Small helpers for reading loosely-typed PDF values.</summary>
    public static class PdfValue
    {
        public static double ToDouble(object o, double fallback = 0)
        {
            if (o is double) return (double)o;
            if (o is int) return (int)o;
            return fallback;
        }

        public static int ToInt(object o, int fallback = 0)
        {
            if (o is double) return (int)Math.Round((double)o);
            if (o is int) return (int)o;
            return fallback;
        }

        public static string NameOf(object o)
        {
            var n = o as PdfName;
            return n == null ? null : n.Value;
        }

        public static string Format(double d)
        {
            return d.ToString(CultureInfo.InvariantCulture);
        }
    }
}
