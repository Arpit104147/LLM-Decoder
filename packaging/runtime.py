"""The AppImage launcher stub (the MIT-licensed type-2 runtime that goes in front of the file system image), copied
out of an AppImage you already have.  python runtime.py <some.AppImage> <out>"""
import struct
import sys

with open(sys.argv[1], "rb") as f:
    head = f.read(64)
    if head[:4] != b"\x7fELF" or head[8:11] != b"AI\x02":
        sys.exit(f"{sys.argv[1]} is not a type-2 AppImage")
    shoff, = struct.unpack_from("<Q", head, 0x28)
    entry, count, names = struct.unpack_from("<HHH", head, 0x3a)
    f.seek(0)
    stub = bytearray(f.read(shoff + entry * count))
sections = [struct.unpack_from("<IIQQQQ", stub, shoff + i * entry) for i in range(count)]
table = sections[names][4]
for name, _, _, _, offset, size in sections:          # blank what belongs to the app it came from
    if bytes(stub[table + name:stub.index(0, table + name)]) in (b".upd_info", b".sig_key", b".sha256_sig", b".digest_md5"):
        stub[offset:offset + size] = bytes(size)
if b".interp\x00" in stub or b"libfuse.so.2" in stub:
    sys.exit("That AppImage has the old runtime that needs libfuse2: pick a newer one")
open(sys.argv[2], "wb").write(stub)
