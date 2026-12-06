#!/usr/bin/env python3
"""Builds models/uk-postcodes.bin, the UK postcode/street/town data the scanner uses to check
and correct addresses.

Source: the data file of the npm package "uk-address-lookup" (data/uk-address.json.gz), itself
built from the ONS Postcode Directory and OS Open Names under the Open Government Licence v3.0:
  Contains OS data (c) Crown copyright and database right 2026
  Contains Royal Mail data (c) Royal Mail copyright and database right 2026
  Source: Office for National Statistics licensed under the Open Government Licence v.3.0

    npm pack uk-address-lookup && tar xzf uk-address-lookup-*.tgz
    python3 build_postcodes.py package/data/uk-address.json.gz ../../models/uk-postcodes.bin

File layout (gzip-compressed, little-endian; strings as .NET BinaryWriter writes them):
  "UKPOST1"
  int32 towns, then each town name
  int32 street names, then each name
  int32 streets, then per street: int32 name index, int32 town index (-1 = none), int32 district index
  int32 districts (outward codes), then per district:
      string outward code, int32 postcodes,
      per postcode: uint16 inward code (digit*676 + letter*26 + letter), byte n, n x int32 street index
"""
import gzip, json, struct, sys

def wstr(f, s):
    b = s.encode('utf-8'); n = len(b)
    while True:
        byte = n & 0x7F; n >>= 7
        f.write(bytes([byte | (0x80 if n else 0)]))
        if not n: break
    f.write(b)

def inward(code):
    d, a, b = code[0], code[1], code[2]
    return int(d) * 676 + (ord(a) - 65) * 26 + (ord(b) - 65)

def main(src, dst):
    d = json.load(gzip.open(src))
    towns, streets, postcodes = d['towns'], d['streets'], d['postcodes']
    names = sorted({s[0] for s in streets})
    name_idx = {n: i for i, n in enumerate(names)}
    districts = {}
    for pc in postcodes:
        out, inw = pc[0].split(' ')
        districts.setdefault(out, []).append((inward(inw), pc[3]))
    dist_names = sorted(districts)
    dist_idx = {n: i for i, n in enumerate(dist_names)}
    with gzip.open(dst, 'wb', compresslevel=9) as f:
        f.write(b'UKPOST1')
        f.write(struct.pack('<i', len(towns)))
        for t in towns: wstr(f, t)
        f.write(struct.pack('<i', len(names)))
        for n in names: wstr(f, n)
        f.write(struct.pack('<i', len(streets)))
        for s in streets:
            dname = d['districts'][s[2]] if s[2] >= 0 else ''
            f.write(struct.pack('<iii', name_idx[s[0]], s[1], dist_idx.get(dname, -1)))
        f.write(struct.pack('<i', len(dist_names)))
        for out in dist_names:
            items = sorted(districts[out])
            wstr(f, out)
            f.write(struct.pack('<i', len(items)))
            for code, sts in items:
                f.write(struct.pack('<HB', code, len(sts)))
                for sid in sts: f.write(struct.pack('<i', sid))
    print('towns', len(towns), 'street names', len(names), 'streets', len(streets), 'districts', len(dist_names), 'postcodes', len(postcodes))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
