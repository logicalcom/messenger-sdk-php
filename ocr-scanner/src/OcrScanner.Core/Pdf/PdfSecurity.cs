using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;

namespace OcrScanner.Pdf
{
    /// <summary>
    /// PDF Standard Security Handler (revisions 2-6) for files that open without a password
    /// (empty user password, e.g. "no printing/copying" restrictions). Uses the RC4/MD5/AES/SHA
    /// primitives that ship with .NET Framework.
    /// </summary>
    internal sealed class PdfSecurity
    {
        private static readonly byte[] Padding =
        {
            0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08,
            0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80, 0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A
        };

        private enum Method { None, Rc4, AesV2, AesV3 }

        private readonly byte[] _fileKey;
        private readonly Method _streamMethod;
        private readonly Method _stringMethod;
        public int EncryptDictObject = -1;

        public PdfSecurity(PdfDictionary enc, PdfArray ids)
        {
            string filter = PdfValue.NameOf(enc.Get("Filter"));
            if (filter != "Standard") throw new NotSupportedException("Unsupported PDF security handler: " + filter);

            int v = PdfValue.ToInt(enc.Get("V"));
            int r = PdfValue.ToInt(enc.Get("R"));
            int lengthBits = PdfValue.ToInt(enc.Get("Length"), 40);
            byte[] o = Bytes(enc.Get("O"));
            byte[] u = Bytes(enc.Get("U"));
            int p = PdfValue.ToInt(enc.Get("P"));
            bool encryptMetadata = !(enc.Get("EncryptMetadata") is bool) || (bool)enc.Get("EncryptMetadata");
            byte[] id0 = ids != null && ids.Count > 0 && ids[0] is PdfString ? ((PdfString)ids[0]).Bytes : new byte[0];

            if (v == 4 || v == 5)
            {
                _streamMethod = CryptFilterMethod(enc, PdfValue.NameOf(enc.Get("StmF")));
                _stringMethod = CryptFilterMethod(enc, PdfValue.NameOf(enc.Get("StrF")));
            }
            else
            {
                _streamMethod = _stringMethod = Method.Rc4;
            }

            if (r >= 5)
            {
                _fileKey = AesV3Key(r, u, Bytes(enc.Get("UE")));
            }
            else
            {
                int n = r == 2 ? 5 : Math.Max(5, Math.Min(16, lengthBits / 8));
                _fileKey = Rc4Key(r, n, o, p, id0, encryptMetadata);
                if (!CheckUserPassword(r, u, id0))
                {
                    throw new NotSupportedException("This PDF is protected by an open password, which is not supported.");
                }
            }
        }

        private static byte[] Bytes(object o)
        {
            var s = o as PdfString;
            return s == null ? new byte[0] : s.Bytes;
        }

        private static Method CryptFilterMethod(PdfDictionary enc, string name)
        {
            if (name == null || name == "Identity") return name == null ? Method.Rc4 : Method.None;
            var cf = enc.Get("CF") as PdfDictionary;
            var f = cf == null ? null : cf.Get(name) as PdfDictionary;
            string cfm = f == null ? null : PdfValue.NameOf(f.Get("CFM"));
            switch (cfm)
            {
                case "AESV2": return Method.AesV2;
                case "AESV3": return Method.AesV3;
                case "None": return Method.None;
                default: return Method.Rc4;
            }
        }

        // ------------------------------------------------------------------ R2-R4

        private byte[] Rc4Key(int r, int n, byte[] o, int p, byte[] id0, bool encryptMetadata)
        {
            var input = new MemoryStream();
            input.Write(Padding, 0, 32); // empty password -> padding only
            input.Write(o, 0, Math.Min(32, o.Length));
            input.Write(BitConverter.GetBytes(p), 0, 4); // little-endian on Windows/x86
            input.Write(id0, 0, id0.Length);
            if (r >= 4 && !encryptMetadata) input.Write(new byte[] { 0xFF, 0xFF, 0xFF, 0xFF }, 0, 4);
            using (var md5 = MD5.Create())
            {
                byte[] hash = md5.ComputeHash(input.ToArray());
                if (r >= 3)
                {
                    for (int i = 0; i < 50; i++) hash = md5.ComputeHash(hash, 0, n);
                }
                return hash.Take(n).ToArray();
            }
        }

        private bool CheckUserPassword(int r, byte[] u, byte[] id0)
        {
            if (u.Length < 16) return true; // can't check; try anyway
            if (r == 2)
            {
                byte[] x = Rc4(_fileKey, Padding);
                return x.SequenceEqual(u.Take(32));
            }
            using (var md5 = MD5.Create())
            {
                byte[] h = md5.ComputeHash(Padding.Concat(id0).ToArray());
                byte[] x = Rc4(_fileKey, h);
                for (int i = 1; i <= 19; i++)
                {
                    byte[] k = _fileKey.Select(b => (byte)(b ^ i)).ToArray();
                    x = Rc4(k, x);
                }
                return x.Take(16).SequenceEqual(u.Take(16));
            }
        }

        // ------------------------------------------------------------------ R5-R6 (AES-256)

        private static byte[] AesV3Key(int r, byte[] u, byte[] ue)
        {
            if (u.Length < 48 || ue.Length < 32) throw new InvalidDataException("Malformed AES-256 encryption dictionary.");
            byte[] validationSalt = u.Skip(32).Take(8).ToArray();
            byte[] keySalt = u.Skip(40).Take(8).ToArray();
            byte[] check = Hash(r, new byte[0], validationSalt, new byte[0]);
            if (!check.Take(32).SequenceEqual(u.Take(32)))
            {
                throw new NotSupportedException("This PDF is protected by an open password, which is not supported.");
            }
            byte[] intermediate = Hash(r, new byte[0], keySalt, new byte[0]);
            using (var aes = Aes.Create())
            {
                aes.Mode = CipherMode.CBC;
                aes.Padding = PaddingMode.None;
                aes.Key = intermediate.Take(32).ToArray();
                aes.IV = new byte[16];
                using (var d = aes.CreateDecryptor()) return d.TransformFinalBlock(ue, 0, 32);
            }
        }

        /// <summary>Algorithm 2.A (R5) / 2.B (R6) password hash.</summary>
        private static byte[] Hash(int r, byte[] password, byte[] salt, byte[] udata)
        {
            byte[] k;
            using (var sha = SHA256.Create()) k = sha.ComputeHash(password.Concat(salt).Concat(udata).ToArray());
            if (r == 5) return k;

            byte[] e = null;
            for (int i = 0; i < 64 || e[e.Length - 1] > i - 32; i++)
            {
                byte[] block = password.Concat(k).Concat(udata).ToArray();
                var k1 = new byte[block.Length * 64];
                for (int j = 0; j < 64; j++) Buffer.BlockCopy(block, 0, k1, j * block.Length, block.Length);
                using (var aes = Aes.Create())
                {
                    aes.Mode = CipherMode.CBC;
                    aes.Padding = PaddingMode.None;
                    aes.Key = k.Take(16).ToArray();
                    aes.IV = k.Skip(16).Take(16).ToArray();
                    using (var enc = aes.CreateEncryptor()) e = enc.TransformFinalBlock(k1, 0, k1.Length);
                }
                int mod = 0;
                for (int j = 0; j < 16; j++) mod += e[j];
                mod %= 3;
                HashAlgorithm h = mod == 0 ? (HashAlgorithm)SHA256.Create() : mod == 1 ? (HashAlgorithm)SHA384.Create() : SHA512.Create();
                using (h) k = h.ComputeHash(e);
            }
            return k.Take(32).ToArray();
        }

        // ------------------------------------------------------------------ object decryption

        public void DecryptStream(PdfStream stream)
        {
            // A stream with an explicit /Crypt filter set to Identity is not encrypted.
            var filter = stream.Dictionary.Get("Filter");
            if (filter is PdfName && ((PdfName)filter).Value == "Crypt") return;
            var arr = filter as PdfArray;
            if (arr != null && arr.Count > 0 && arr[0] is PdfName && ((PdfName)arr[0]).Value == "Crypt") return;
            stream.RawData = Decrypt(stream.RawData, stream.ObjectNumber, stream.Generation, _streamMethod);
        }

        public object DecryptStrings(object value, int num, int gen)
        {
            var s = value as PdfString;
            if (s != null)
            {
                s.Bytes = Decrypt(s.Bytes, num, gen, _stringMethod);
                return s;
            }
            var arr = value as PdfArray;
            if (arr != null)
            {
                for (int i = 0; i < arr.Count; i++) arr[i] = DecryptStrings(arr[i], num, gen);
                return arr;
            }
            var dict = value as PdfDictionary;
            if (dict != null)
            {
                foreach (string key in dict.Keys.ToList()) dict[key] = DecryptStrings(dict[key], num, gen);
            }
            return value;
        }

        private byte[] Decrypt(byte[] data, int num, int gen, Method method)
        {
            if (method == Method.None || data.Length == 0) return data;
            try
            {
                if (method == Method.AesV3) return AesDecrypt(_fileKey, data);
                byte[] key = ObjectKey(num, gen, method == Method.AesV2);
                return method == Method.AesV2 ? AesDecrypt(key, data) : Rc4(key, data);
            }
            catch (CryptographicException)
            {
                return data;
            }
        }

        private byte[] ObjectKey(int num, int gen, bool aes)
        {
            var input = new MemoryStream();
            input.Write(_fileKey, 0, _fileKey.Length);
            input.WriteByte((byte)num);
            input.WriteByte((byte)(num >> 8));
            input.WriteByte((byte)(num >> 16));
            input.WriteByte((byte)gen);
            input.WriteByte((byte)(gen >> 8));
            if (aes) input.Write(Encoding.ASCII.GetBytes("sAlT"), 0, 4);
            using (var md5 = MD5.Create())
            {
                return md5.ComputeHash(input.ToArray()).Take(Math.Min(_fileKey.Length + 5, 16)).ToArray();
            }
        }

        private static byte[] AesDecrypt(byte[] key, byte[] data)
        {
            if (data.Length < 32 || data.Length % 16 != 0) return new byte[0];
            using (var aes = Aes.Create())
            {
                aes.Mode = CipherMode.CBC;
                aes.Padding = PaddingMode.PKCS7;
                aes.Key = key;
                aes.IV = data.Take(16).ToArray();
                using (var d = aes.CreateDecryptor()) return d.TransformFinalBlock(data, 16, data.Length - 16);
            }
        }

        private static byte[] Rc4(byte[] key, byte[] data)
        {
            var s = new byte[256];
            for (int i = 0; i < 256; i++) s[i] = (byte)i;
            for (int i = 0, j = 0; i < 256; i++)
            {
                j = (j + s[i] + key[i % key.Length]) & 255;
                byte t = s[i]; s[i] = s[j]; s[j] = t;
            }
            var output = new byte[data.Length];
            for (int n = 0, i = 0, j = 0; n < data.Length; n++)
            {
                i = (i + 1) & 255;
                j = (j + s[i]) & 255;
                byte t = s[i]; s[i] = s[j]; s[j] = t;
                output[n] = (byte)(data[n] ^ s[(s[i] + s[j]) & 255]);
            }
            return output;
        }
    }
}
