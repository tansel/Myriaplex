#!/usr/bin/env python3
"""Scan whatever signal data is on the box into a manifest.

Sources are declared here rather than discovered blindly, because the label
situation differs per source and getting that wrong would quietly poison every
downstream experiment:

  barcodes10k   simulated, labels in the read id, a single synthetic run
  seqtagger_*   real, but shipped with no per-read barcode labels
  warpdemux     real, multiple runs; labels come from the run metadata and are
                only attached once the tarballs are extracted and checked
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.io import build_manifest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data")


def sources(include: set[str], max_reads: int | None):
    out = []
    if "sim" in include:
        out.append({"path": os.path.join(DATA, "barcodes10k", "*.slow5"),
                    "lab": "sim", "max_reads": max_reads})
    if "crg" in include:
        out.append({"path": os.path.join(DATA, "seqtagger_rna002", "*.fast5"),
                    "lab": "crg", "chemistry": "RNA002", "max_reads": max_reads})
        out.append({"path": os.path.join(DATA, "seqtagger_rna004", "*.fast5"),
                    "lab": "crg", "chemistry": "RNA004", "max_reads": max_reads})
    if "warpdemux" in include:
        base = os.path.join(DATA, "warpdemux_rna004", "extracted")
        for run in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            out.append({"path": os.path.join(base, run, "**", "*.pod5"),
                        "lab": "kleist", "chemistry": "RNA004", "run_id": run,
                        "max_reads": max_reads})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include", default="sim,crg",
                    help="comma separated: sim, crg, warpdemux")
    ap.add_argument("--max-reads", type=int, default=None,
                    help="cap reads per file, for a quick pass")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "manifest.npz"))
    args = ap.parse_args()

    include = {s.strip() for s in args.include.split(",") if s.strip()}
    srcs = sources(include, args.max_reads)
    if not srcs:
        sys.exit(f"no sources matched {include}")

    print(f"scanning {len(srcs)} source patterns", flush=True)
    t0 = time.time()
    man, reports = build_manifest(srcs)
    dt = time.time() - t0

    if len(man) == 0:
        sys.exit("scan produced no reads; nothing to write")

    man.save(args.out)
    summary = man.summary()
    summary["scan_seconds"] = round(dt, 1)
    summary["sources"] = [
        {k: v for k, v in r.items() if k != "header"} for r in reports]
    with open(args.out.replace(".npz", "_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print(json.dumps({k: v for k, v in summary.items() if k != "sources"},
                     indent=2, default=str))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
