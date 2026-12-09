#!/usr/bin/env python3
"""Read every read identifier from the per-barcode BAMs, once, and cache it.

A first attempt sampled the first few thousand identifiers per barcode and
matched none of them against a POD5 holding 441,455 reads. The identifiers were
fine; the sample was. Each BAM covers the whole run and one POD5 covers a slice
of it, so a prefix of one need not intersect the other at all.

Output is a TSV of read_id and barcode, small enough to keep and reuse, so no
later step has to parse 45 GB of BAM again.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-boundaries", action="store_true",
                    help="also emit Dorado's ts and pa boundaries per read. ts "
                         "is the samples it trimmed before basecalling, which is "
                         "the adapter and barcode region, and pa carries its "
                         "poly(A) boundaries. Neither comes from our segmenter, "
                         "so they are supervision a boundary head can trust.")
    ap.add_argument("--include-unclassified", action="store_true",
                    help="record Dorado's unclassified reads as barcode 0; they "
                         "are the reads it declined and are useful for the "
                         "rejection analysis")
    args = ap.parse_args()

    import pysam

    counts = Counter()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n = 0
    with open(args.out, "w") as out:
        for d in sorted(glob.glob(os.path.join(args.bam_dir, "*"))):
            if not os.path.isdir(d):
                continue
            name = os.path.basename(d)
            if name.startswith("barcode"):
                bc = int(name.replace("barcode", ""))
            elif name == "unclassified":
                if not args.include_unclassified:
                    continue
                bc = 0
            else:
                continue
            for f in sorted(glob.glob(os.path.join(d, "*.bam"))):
                with pysam.AlignmentFile(f, "rb", check_sq=False) as fh:
                    for rec in fh:
                        if args.with_boundaries:
                            t = dict(rec.tags)
                            ts = t.get("ts", -1)
                            pa = t.get("pa")
                            pa1 = int(pa[1]) if pa is not None and len(pa) > 1 else -1
                            pa2 = int(pa[2]) if pa is not None and len(pa) > 2 else -1
                            out.write(f"{rec.query_name}\t{bc}\t{ts}\t{pa1}\t{pa2}\n")
                        else:
                            out.write(f"{rec.query_name}\t{bc}\n")
                        counts[bc] += 1
                        n += 1
                        if n % 1_000_000 == 0:
                            print(f"    {n:,} identifiers", flush=True)
            print(f"  {name}: {counts[bc]:,}", flush=True)

    print(f"\n  wrote {n:,} read identifiers to {args.out}")
    print(f"  barcodes: {sorted(k for k in counts if k)}")
    if 0 in counts:
        print(f"  unclassified: {counts[0]:,} "
              f"({counts[0]/n:.1%} of all reads, Dorado declined these)")


if __name__ == "__main__":
    main()
