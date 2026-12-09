"""Hold the transcript constant, vary only the barcode.

The post-barcode control already shows DRB004's transcript region carries no
barcode information, sitting at chance. This is the complementary test: instead
of removing the transcript from the window, hold it fixed. Reads are grouped by
where they align on the genome, only regions covered by all four barcodes are
kept, and an equal number is drawn per barcode within each region. The four
classes then have the same transcript composition by construction, so anything
separating them is the barcode.

Alignments come from Oxford Nanopore's own analysis tree, not from us.
"""
from __future__ import annotations
import argparse, collections, json, sys
from pathlib import Path
import numpy as np, pysam
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from myriaplex.io import Manifest

ap = argparse.ArgumentParser()
ap.add_argument("--aln-dirs", nargs="+", default=["/tmp/aln"],
                help="one directory per sequencing run. Both runs are needed: "
                     "the split is cross-run, and alignments from a single run "
                     "cannot supply a held-out one.")
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--bin", type=int, default=2000, help="genomic bin size")
ap.add_argument("--min-per-bc", type=int, default=8, help="reads per barcode per region")
ap.add_argument("--max-reads", type=int, default=400000)
args = ap.parse_args()

# read_id -> region, per barcode
region = {}
per_bc_region = collections.defaultdict(collections.Counter)
for d in args.aln_dirs:
    for bi, bc in enumerate(("barcode01","barcode02","barcode03","barcode04")):
        f = Path(d) / f"{bc}.bam"
        if not f.exists():
            print(f"  missing {f}"); continue
        n = 0
        b = pysam.AlignmentFile(str(f), "rb")
        for r in b:
            if r.is_unmapped or r.is_secondary or r.is_supplementary: continue
            key = (r.reference_name, r.reference_start // args.bin)
            region[r.query_name] = key
            per_bc_region[key][bi] += 1
            n += 1
        print(f"  {Path(d).name}/{bc}: {n:,} primary alignments")

full = [k for k, c in per_bc_region.items() if len(c) == 4 and min(c.values()) >= args.min_per_bc]
print(f"  {len(per_bc_region):,} regions seen, {len(full):,} covered by all four barcodes "
      f"with >= {args.min_per_bc} reads each")
if not full:
    raise SystemExit("  no regions are covered by all four barcodes; lower --min-per-bc")

man = Manifest.load(args.manifest)
rid_to_row = {rid: i for i, rid in enumerate(man.read_id)}
keep_regions = set(full)

# collect rows per (region, barcode), then take an equal number per barcode
by = collections.defaultdict(lambda: collections.defaultdict(list))
for rid, key in region.items():
    if key not in keep_regions: continue
    row = rid_to_row.get(rid.encode())
    if row is None: continue
    bc = int(man.barcode_code[row])
    by[key][bc].append(row)

rng = np.random.default_rng(0)
rows = []
for key, d in by.items():
    if len(d) < 4: continue
    k = min(len(v) for v in d.values())
    for bc, v in d.items():
        v = np.array(v)
        rows.append(rng.choice(v, k, replace=False) if v.size > k else v)
rows = np.sort(np.concatenate(rows)) if rows else np.array([], dtype=int)
print(f"  {rows.size:,} reads after equalising barcodes within each region")
if rows.size > args.max_reads:
    rows = np.sort(rng.choice(rows, args.max_reads, replace=False))

cnt = collections.Counter(man.barcode_code[rows].tolist())
print(f"  per barcode: {dict(sorted(cnt.items()))}")
runs = collections.Counter(man.run_code[rows].tolist())
print(f"  per run: {dict(sorted(runs.items()))}  (cross-run split needs two)")

for name in ("read_id","file_idx","locator","barcode_code","run_code","lab_code","chem_code","n_samples"):
    setattr(man, name, getattr(man, name)[rows])
man.save(args.out)
print(f"  wrote {args.out}")
Path(args.out + ".json").write_text(json.dumps({
    "experiment": "transcript_matched_manifest",
    "bin": args.bin, "min_per_bc": args.min_per_bc,
    "regions_all_four": len(full), "n_reads": int(rows.size),
    "per_barcode": {str(k): v for k, v in sorted(cnt.items())},
    "note": ("Every genomic region contributes the same number of reads to each "
             "barcode, so transcript composition is identical across classes by "
             "construction. Alignments are Oxford Nanopore's own."),
}, indent=2), encoding="utf-8")
