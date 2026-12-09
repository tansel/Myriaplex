#!/usr/bin/env python3
"""Emit the SCBC barcode sequences named to match our manifests.

SeqTagger ships the 96 SCBC barcodes in models/b96_RNA002. Those are the same
barcodes as the DeePlexiCon spatial set: the training runs are literally named
SCBC_training_1to24 and the barcode table is SCBC-01 to SCBC-96. That is what
makes the zero-shot probe possible on real reads, because a barcode's sequence
is what lets its signal be synthesised.

Our manifests name barcodes by range and number, `1to24_bc11`, so the mapping
is barcode 11 to SCBC-11 to Barcode_11 in SeqTagger's fasta.

Which part of the construct to simulate is an empirical question, so all the
variants are emitted and the probe decides:

  barcode   the 37-mer alone, what SeqTagger's fasta holds
  oligoA    the 47-mer ligation oligo containing the barcode
  oligoB    the 66-mer complement, which carries the polyA stretch
  full      oligoA then oligoB, the whole construct

The real signal window spans roughly 7,000 samples of adapter, barcode and
polyA, far more than a 37-mer accounts for, so the shorter variants are
expected to match poorly. Reporting all of them is cheaper than guessing.
"""

from __future__ import annotations

import argparse
import os

RANGES = {"1to24": (1, 24), "25to48": (25, 48),
          "49to72": (49, 72), "73to96": (73, 96)}


def load(tsv: str) -> dict[int, dict[str, str]]:
    out = {}
    with open(tsv) as fh:
        for i, line in enumerate(fh):
            if i == 0:
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 4 or not p[0].startswith("SCBC-"):
                continue
            n = int(p[0].split("-")[1])
            out[n] = {"oligoA": p[2].replace("/5Phos/", "").strip(),
                      "oligoB": p[3].strip()}
    return out


def load_fa(fa: str) -> dict[int, str]:
    out, n = {}, None
    with open(fa) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                parts = line[1:].split()
                n = int(parts[0].split("_")[1])
            elif line and n is not None:
                out[n] = line
                n = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.path.expanduser(
        "~/Dev/Myriaplex/tools/SeqTagger/models/b96_RNA002"))
    ap.add_argument("--outdir", default=os.path.expanduser("~/Dev/Myriaplex/data/scbc"))
    args = ap.parse_args()

    oligos = load(os.path.join(args.models, "barcodes.tsv"))
    barcodes = load_fa(os.path.join(args.models, "barcodes.fa"))
    print(f"loaded {len(oligos)} oligo pairs and {len(barcodes)} barcode sequences")

    variants = {
        "barcode": lambda n: barcodes.get(n, ""),
        "oligoA": lambda n: oligos.get(n, {}).get("oligoA", ""),
        "oligoB": lambda n: oligos.get(n, {}).get("oligoB", ""),
        "full": lambda n: (oligos.get(n, {}).get("oligoA", "")
                           + oligos.get(n, {}).get("oligoB", "")),
    }

    os.makedirs(args.outdir, exist_ok=True)
    for vname, fn in variants.items():
        path = os.path.join(args.outdir, f"scbc_{vname}.fa")
        written, lengths = 0, []
        with open(path, "w") as fh:
            for rng, (lo, hi) in RANGES.items():
                for n in range(lo, hi + 1):
                    seq = fn(n)
                    if not seq:
                        continue
                    # Named exactly as the manifest names the class, so the
                    # probe can join them without a lookup table.
                    fh.write(f">{rng}_bc{n}\n{seq}\n")
                    written += 1
                    lengths.append(len(seq))
        print(f"  {vname:8s} {written:>4} entries, "
              f"length {min(lengths)} to {max(lengths)} -> {path}")


if __name__ == "__main__":
    main()
