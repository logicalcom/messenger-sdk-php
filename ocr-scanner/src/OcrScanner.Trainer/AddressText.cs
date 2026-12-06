using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;

namespace OcrScanner.Trainer
{
    /// <summary>
    /// Makes up text lines like those on UK envelopes: names, house numbers and streets, towns,
    /// counties and postcodes (real streets, towns and postcodes from training/uk-addresses.tsv),
    /// plus ordinary English words so the model doesn't only know addresses.
    /// </summary>
    internal sealed class AddressText
    {
        private readonly List<string[]> _rows = new List<string[]>();
        private readonly string[] _words;

        private static readonly string[] FirstNames =
        {
            "James","John","Robert","Michael","David","William","Richard","Thomas","Mark","Paul","Andrew","Peter","Stephen",
            "Christopher","Daniel","Matthew","Anthony","George","Edward","Charles","Joseph","Simon","Ian","Gary","Kevin",
            "Martin","Neil","Graham","Alan","Colin","Keith","Brian","Philip","Stuart","Craig","Lee","Jason","Wayne","Darren",
            "Oliver","Harry","Jack","Charlie","Jacob","Alfie","Noah","Oscar","Leo","Freddie","Archie","Henry","Theo","Arthur",
            "Mohammed","Muhammad","Ali","Ahmed","Hassan","Raj","Sanjay","Arjun","Kwame","Tomasz","Piotr","Liam","Sean","Callum",
            "Mary","Patricia","Linda","Barbara","Elizabeth","Jennifer","Susan","Margaret","Sarah","Karen","Helen","Sandra",
            "Julie","Claire","Emma","Rachel","Rebecca","Laura","Hannah","Charlotte","Sophie","Amelia","Olivia","Isla","Ava",
            "Emily","Grace","Lily","Freya","Ella","Mia","Poppy","Jessica","Lucy","Katie","Louise","Nicola","Joanne","Dawn",
            "Gillian","Janet","Christine","Pauline","Jean","Doreen","Sheila","Brenda","Fatima","Aisha","Priya","Anita","Siobhan",
            "Eilidh","Megan","Rhian","Ffion","Bethan","Niamh","Zofia","Agnieszka","Chloe","Jade","Kerry","Stacey","Natalie"
        };

        private static readonly string[] Surnames =
        {
            "Smith","Jones","Williams","Taylor","Brown","Davies","Evans","Wilson","Thomas","Johnson","Roberts","Robinson",
            "Thompson","Wright","Walker","White","Edwards","Hughes","Green","Hall","Lewis","Harris","Clarke","Patel","Jackson",
            "Wood","Turner","Martin","Cooper","Hill","Ward","Morris","Moore","Clark","Lee","King","Baker","Harrison","Morgan",
            "Allen","James","Scott","Phillips","Watson","Davis","Parker","Price","Bennett","Young","Griffiths","Mitchell",
            "Kelly","Cook","Carter","Richardson","Bailey","Collins","Bell","Shaw","Murphy","Miller","Cox","Richards","Khan",
            "Marshall","Anderson","Simpson","Ellis","Adams","Singh","Begum","Wilkinson","Foster","Chapman","Powell","Webb",
            "Rogers","Gray","Mason","Ali","Hunt","Hussain","Campbell","Matthews","Owen","Palmer","Holmes","Mills","Barnes",
            "Knight","Lloyd","Butler","Russell","Barker","Fisher","Stevens","Jenkins","Murray","Dixon","Harvey","Graham",
            "Pearson","Ahmed","Fletcher","Walsh","Kaur","Gibson","Howard","Andrews","Stewart","Elliott","Reynolds","Saunders",
            "Payne","Fox","Ford","Pearce","Day","Brooks","West","Lawrence","Cole","Atkinson","Bradley","Spencer","Gill",
            "Dawson","Ball","Burton","O'Brien","Watts","Rose","Booth","Perry","Ryan","Grant","Wells","Armstrong","Francis",
            "Rees","Hayes","Hart","Hudson","Newman","Barrett","Webster","Hunter","Gregory","Carr","Lowe","Page","Marsh",
            "Riley","Dunn","Woods","Parsons","Berry","Stone","Reid","Holland","Hawkins","Harding","Porter","Robertson",
            "Newton","Oliver","Reed","Kennedy","Williamson","Bird","Gardner","Shah","Dean","Lane","Cooke","Bates","Henderson",
            "Parry","Burgess","Bishop","Walton","Burns","Nicholson","Shepherd","Ross","Cross","Long","Freeman","Warren",
            "Nicholls","Hamilton","Byrne","Sutton","McDonald","Yates","Hodgson","Robson","Curtis","Hopkins","O'Connor",
            "Macdonald","MacLeod","McKenzie","Fraser","Nowak","Kowalski","Okafor","Mensah","Chowdhury","Rahman","Nguyen",
            "Wong","Chen","Lin","Fitzgerald","Llewellyn","Pritchard","Vaughan","Ffrench-Smith","Ashworth","Whitehead"
        };

        private static readonly string[] Titles = { "Mr", "Mrs", "Ms", "Miss", "Dr", "Mr.", "Mrs.", "Dr.", "Prof", "Rev", "Mx", "Sir", "Lady" };

        private static readonly string[] Counties =
        {
            "Surrey","Kent","Essex","Hampshire","Berkshire","Buckinghamshire","Hertfordshire","Middlesex","Sussex",
            "West Sussex","East Sussex","Oxfordshire","Wiltshire","Dorset","Devon","Cornwall","Somerset","Gloucestershire",
            "Worcestershire","Warwickshire","Staffordshire","Shropshire","Cheshire","Lancashire","Merseyside","Cumbria",
            "Yorkshire","North Yorkshire","West Yorkshire","South Yorkshire","East Yorkshire","Lincolnshire","Norfolk",
            "Suffolk","Cambridgeshire","Northamptonshire","Leicestershire","Nottinghamshire","Derbyshire","Rutland",
            "Bedfordshire","Herefordshire","Northumberland","Durham","Co. Durham","Tyne and Wear","West Midlands",
            "Greater Manchester","Isle of Wight","Gwynedd","Powys","Dyfed","Gwent","Glamorgan","Clwyd","Fife","Lothian",
            "Lanarkshire","Ayrshire","Perthshire","Aberdeenshire","Highland","Argyll","Co. Antrim","Co. Down","Tyrone"
        };

        private static readonly string[] Organisations =
        {
            "Ltd","Limited","plc","& Co","& Sons","Partners","LLP","Accounts Department","Customer Services","Head Office",
            "Returns Dept","Human Resources","The Manager","The Occupier","The Secretary","Payroll","Reception","Sales Ledger"
        };

        private static readonly string[] Units = { "Flat", "Apartment", "Unit", "Suite", "Room", "Studio", "Floor", "Block" };
        private static readonly string[] HouseNames =
        {
            "Rose Cottage","The Old Rectory","Orchard House","The Barn","Ivy Cottage","Mill House","The Coach House",
            "Holly Lodge","Meadow View","The Stables","Hillside","Woodlands","The Laurels","Fairview","Oak Lodge"
        };

        public AddressText(string tsvPath, string wordListPath)
        {
            if (tsvPath != null && File.Exists(tsvPath))
            {
                foreach (string line in File.ReadLines(tsvPath, Encoding.UTF8))
                {
                    if (line.StartsWith("#", StringComparison.Ordinal)) continue;
                    var parts = line.Split('\t');
                    if (parts.Length >= 3) _rows.Add(new[] { parts[0], StripAccents(parts[1]), StripAccents(parts[2]) });
                }
            }
            if (_rows.Count == 0) _rows.Add(new[] { "SW1A 1AA", "Downing Street", "London" });
            _words = wordListPath != null && File.Exists(wordListPath)
                ? File.ReadAllLines(wordListPath).Where(w => w.Length >= 2).ToArray()
                : new[] { "the", "and", "letter", "parcel", "post" };
        }

        public int AddressCount { get { return _rows.Count; } }

        private static string StripAccents(string s)
        {
            var sb = new StringBuilder(s.Length);
            foreach (char c in s.Normalize(NormalizationForm.FormD))
            {
                if (CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark) sb.Append(c);
            }
            return sb.ToString().Normalize(NormalizationForm.FormC);
        }

        private static T Pick<T>(Random r, IList<T> list) { return list[r.Next(list.Count)]; }

        /// <summary>One random line of text.</summary>
        public string Next(Random r)
        {
            string s;
            double k = r.NextDouble();
            var row = Pick(r, _rows);
            if (k < 0.15) s = NameLine(r);
            else if (k < 0.33) s = StreetLine(r, row[1]);
            else if (k < 0.45) s = row[2];
            else if (k < 0.58) s = row[0];
            else if (k < 0.66) s = row[2] + (r.NextDouble() < 0.3 ? ", " : " ") + row[0];
            else if (k < 0.71) s = Pick(r, Counties);
            else if (k < 0.75) s = Organisation(r);
            else if (k < 0.80) s = row[2] + (r.NextDouble() < 0.5 ? ", " : " ") + Pick(r, Counties);
            else if (k < 0.93) s = Words(r, 1 + r.Next(4));
            else s = Odd(r);

            double c = r.NextDouble();
            if (c < 0.28) s = s.ToUpperInvariant();
            else if (c < 0.33) s = s.ToLowerInvariant();
            return s;
        }

        private string NameLine(Random r)
        {
            string first = Pick(r, FirstNames), last = Pick(r, Surnames);
            switch (r.Next(7))
            {
                case 0: return Pick(r, Titles) + " " + first[0] + " " + last;
                case 1: return Pick(r, Titles) + " " + first[0] + "." + (r.NextDouble() < 0.5 ? " " + Pick(r, FirstNames)[0] + "." : "") + " " + last;
                case 2: return first + " " + last;
                case 3: return Pick(r, Titles) + " " + first + " " + last;
                case 4: return Pick(r, Titles) + " & " + Pick(r, Titles) + " " + last;
                case 5: return (r.NextDouble() < 0.5 ? "FAO " : "c/o ") + first + " " + last;
                default: return first + " " + Pick(r, FirstNames)[0] + " " + last;
            }
        }

        private string StreetLine(Random r, string street)
        {
            int n = 1 + (int)(Math.Pow(r.NextDouble(), 2.5) * 300);
            string num = n.ToString(CultureInfo.InvariantCulture);
            if (r.NextDouble() < 0.08) num += (char)('a' + r.Next(4));
            if (r.NextDouble() < 0.06) num += "-" + (n + 2 + r.Next(6)).ToString(CultureInfo.InvariantCulture);
            switch (r.Next(10))
            {
                case 0: return Pick(r, Units) + " " + (1 + r.Next(40)) + (r.NextDouble() < 0.5 ? ", " : " ") + num + " " + street;
                case 1: return Pick(r, HouseNames) + (r.NextDouble() < 0.5 ? ", " : " ") + street;
                case 2: return street;
                case 3: return Pick(r, Units) + " " + (1 + r.Next(40)) + (r.NextDouble() < 0.5 ? "" : Pick(r, new[] { "A", "B", "C" }));
                case 4: return num + ", " + street;
                default: return num + " " + street;
            }
        }

        private string Organisation(Random r)
        {
            string w = Capitalise(Pick(r, _words));
            switch (r.Next(4))
            {
                case 0: return Pick(r, Surnames) + " " + Pick(r, Organisations);
                case 1: return w + " " + Capitalise(Pick(r, _words)) + " " + Pick(r, Organisations);
                case 2: return Pick(r, Organisations);
                default: return "PO Box " + (1 + r.Next(9999)).ToString(CultureInfo.InvariantCulture);
            }
        }

        private string Words(Random r, int n)
        {
            var parts = new List<string>();
            for (int i = 0; i < n; i++)
            {
                string w = Pick(r, _words);
                if (r.NextDouble() < 0.4) w = Capitalise(w);
                parts.Add(w);
            }
            string s = string.Join(" ", parts);
            if (r.NextDouble() < 0.15) s += Pick(r, new[] { ",", ".", "!", "?", ":", ";" });
            return s;
        }

        private static string Odd(Random r)
        {
            const string sym = "!\"#%&'()*+,-./:;=?@£";
            switch (r.Next(6))
            {
                case 0: return "Tel: 0" + Digits(r, 4) + " " + Digits(r, 6);
                case 1: return "Ref: " + (char)('A' + r.Next(26)) + (char)('A' + r.Next(26)) + Digits(r, 5 + r.Next(4));
                case 2: return Digits(r, 1 + r.Next(3)) + "/" + Digits(r, 1 + r.Next(3)) + "/" + Digits(r, 2 + 2 * r.Next(2));
                case 3: return "£" + Digits(r, 1 + r.Next(4)) + "." + Digits(r, 2);
                case 4:
                {
                    var sb = new StringBuilder();
                    int n = 3 + r.Next(10);
                    for (int i = 0; i < n; i++)
                    {
                        double k = r.NextDouble();
                        sb.Append(k < 0.3 ? sym[r.Next(sym.Length)] : k < 0.6 ? (char)('0' + r.Next(10)) : k < 0.8 ? (char)('A' + r.Next(26)) : (char)('a' + r.Next(26)));
                        if (r.NextDouble() < 0.15) sb.Append(' ');
                    }
                    return sb.ToString().Trim();
                }
                default: return "PRIVATE & CONFIDENTIAL";
            }
        }

        private static string Digits(Random r, int n)
        {
            var sb = new StringBuilder(n);
            for (int i = 0; i < n; i++) sb.Append((char)('0' + r.Next(10)));
            return sb.ToString();
        }

        private static string Capitalise(string w)
        {
            return w.Length == 0 ? w : char.ToUpperInvariant(w[0]) + w.Substring(1);
        }
    }
}
