"""Repoint a manifest at files that have moved, and refuse to leave it broken.

A manifest stores paths as recorded at scan time. When a volume comes back under
a different mount point, or a staging directory is cleaned up, the paths still
look plausible and nothing complains until a DataLoader worker hands a missing
filename to slow5lib, which segfaults instead of raising. Torch then reports a
worker death and the real cause sits three layers down.

Takes any number of prefix rewrites, verifies every file afterwards, and will
not write a manifest that still has a missing file in it.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, ".")
from myriaplex.io import Manifest

ap = argparse.ArgumentParser()
ap.add_argument("manifest")
ap.add_argument("--map", action="append", required=True, metavar="OLD=NEW",
                help="prefix rewrite, repeatable")
ap.add_argument("--write", action="store_true", help="without this, only report")
a = ap.parse_args()

pairs = []
for m_ in a.map:
    old, _, new = m_.partition("=")
    if not new:
        sys.exit(f"bad --map {m_!r}, expected OLD=NEW")
    pairs.append((old, new))

man = Manifest.load(a.manifest)
files = list(man.files)
print(f"{len(man)} reads across {len(files)} distinct files")

missing = [f for f in files if not os.path.exists(f)]
print(f"{len(missing)} of {len(files)} files do not exist")

def remap(f):
    for old, new in pairs:
        if f.startswith(old):
            return new + f[len(old):]
    return f

fixed = [remap(f) for f in files]
changed = sum(1 for a_, b_ in zip(files, fixed) if a_ != b_)
still = [f for f in fixed if not os.path.exists(f)]
print(f"{changed} paths rewritten, {len(still)} still missing")
for f in still[:5]:
    print(f"  still missing: {f}")
if still:
    sys.exit("remap does not resolve everything, refusing to write")

total = sum(os.path.getsize(f) for f in fixed)
print(f"all {len(fixed)} files resolve, {total/1e9:.1f} GB total")

if not a.write:
    print("\ndry run. Rerun with --write to apply.")
    sys.exit(0)

man.files = fixed
man.save(a.manifest)
check = Manifest.load(a.manifest)
bad = [f for f in check.files if not os.path.exists(f)]
print(f"\nrewrote {a.manifest}, reloaded: {len(check.files)} files, {len(bad)} missing")
