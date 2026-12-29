"""Rewrite the name/file of a Strata model (header only; weights untouched).
    python tools/smod_rename.py <in.smod> <out.smod> <name>"""
import json, struct, sys
src, dst, name = sys.argv[1:4]
b = open(src, "rb").read()
assert b[:8] == b"STRATAM1"
hl = struct.unpack("<I", b[8:12])[0]
h = json.loads(b[12:12 + hl]); h["name"] = name
nh = json.dumps(h).encode()
open(dst, "wb").write(b"STRATAM1" + struct.pack("<I", len(nh)) + nh + b[12 + hl:])
print("renamed to", name)
