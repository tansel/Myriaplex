"""Build a DRB004 manifest restricted to reads Dorado called confidently.

Dorado's `bi` tag records its barcode match score. Restricting to 1.0 gives the
cleanest labels the release can supply. The subset is imbalanced, 2.6 million
reads for barcode01 against 1.1 million for barcode03, which is a property of
Dorado's confidence rather than of the library, so classes are capped to the
smallest unless told otherwise.
"""
from __future__ import annotations
import argparse, collections, numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from myriaplex.io import Manifest

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--labels", required=True, help="read_id, barcode, score TSV")
ap.add_argument("--out", required=True)
ap.add_argument("--cap", type=int, default=0, help="0 caps to the smallest class")
args = ap.parse_args()

keep = set()
with open(args.labels, encoding="utf-8") as fh:
    for line in fh:
        p = line.split("\t")
        if p: keep.add(p[0].encode())
print(f"  {len(keep):,} high-confidence read ids")

man = Manifest.load(args.manifest)
sel = np.array([rid in keep for rid in man.read_id])
print(f"  {int(sel.sum()):,} of {len(man):,} manifest reads are high confidence")

per = collections.Counter(man.barcode_code[sel].tolist())
print(f"  per barcode before capping: {dict(sorted(per.items()))}")
cap = args.cap or min(per.values())
rng = np.random.default_rng(0)
rows = []
for b, _ in sorted(per.items()):
    idx = np.flatnonzero(sel & (man.barcode_code == b))
    if idx.size > cap:
        idx = np.sort(rng.choice(idx, cap, replace=False))
    rows.append(idx)
rows = np.sort(np.concatenate(rows))
print(f"  capped at {cap:,} per barcode, {rows.size:,} reads total")

for name in ("read_id","file_idx","locator","barcode_code","run_code","lab_code","chem_code","n_samples"):
    setattr(man, name, getattr(man, name)[rows])
man.save(args.out)
chk = Manifest.load(args.out)
print(f"  wrote {args.out}: {len(chk):,} reads, {len(chk.barcodes)} barcodes, runs {list(chk.runs)}")
print(f"  per barcode after: {dict(sorted(collections.Counter(chk.barcode_code.tolist()).items()))}")
