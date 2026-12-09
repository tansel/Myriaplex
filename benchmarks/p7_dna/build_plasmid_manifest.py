"""Build a manifest for ONT's plasmid_2025.04, SQK-RBK114-96 DNA barcoding.

The raw POD5 is flat, every barcode mixed, so the label has to come per read.
The basecall tree carries it: one directory per barcode, and `fetch_plasmid.sh`
has already reduced those to a read_id -> barcode table. This is the same shape
as the DRB004 release and uses the same `scan_pod5(label_map=...)` path.

Barcodes are namespaced by neither run nor replicate: barcode07 means the same
oligo on every flow cell, which is what makes a cross-run split meaningful.
Reads whose identifier is absent from the table are skipped rather than stored
unlabelled, and `unclassified` is kept as its own class so the out-of-index
population is available for the rejection work rather than silently dropped.
"""
from __future__ import annotations

import argparse, glob, json, os, sys
from collections import Counter
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from myriaplex.io import build_manifest                      # noqa: E402
from myriaplex.train import git_commit                       # noqa: E402


def load_labels(path: str, keep_unclassified: bool) -> dict:
    m = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            rid, bc = parts
            if bc == "unclassified" and not keep_unclassified:
                continue
            m[rid] = bc
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True,
                    help="the directory fetch_plasmid.sh wrote into")
    ap.add_argument("--flowcells", nargs="+", required=True,
                    help="raw subdirectory names, e.g. FBC27807_rep1")
    ap.add_argument("--keep-unclassified", action="store_true",
                    help="keep Dorado's unclassified bin as its own class")
    ap.add_argument("--max-reads-per-file", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    sources, summary = [], {}
    for fc in a.flowcells:
        lab = os.path.join(a.data_root, "labels", f"{fc}.tsv")
        if not os.path.exists(lab):
            raise SystemExit(f"no label table for {fc}: {lab}")
        lm = load_labels(lab, a.keep_unclassified)
        pods = sorted(glob.glob(os.path.join(a.data_root, "raw", fc, "*.pod5")))
        if not pods:
            raise SystemExit(f"no pod5 under {a.data_root}/raw/{fc}")
        counts = Counter(lm.values())
        summary[fc] = {"n_labelled_reads": len(lm), "n_pod5": len(pods),
                       "n_barcodes": len(counts),
                       "smallest_barcode": min(counts.items(), key=lambda kv: kv[1]),
                       "largest_barcode": max(counts.items(), key=lambda kv: kv[1])}
        print(f"  {fc}: {len(pods)} pod5, {len(lm):,} labelled reads, "
              f"{len(counts)} barcodes")
        sources.append({"path": os.path.join(a.data_root, "raw", fc, "*.pod5"),
                        "lab": "ont_open_data", "chemistry": "DNA_R10.4.1",
                        "run_id": fc, "label_map": lm,
                        "max_reads": a.max_reads_per_file})

    man, reports = build_manifest(sources)
    man.save(a.out)
    print(f"  wrote {a.out}")

    rec = {"experiment": "build_plasmid_manifest",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "git_commit": git_commit(),
           "dataset": "ont-open-data plasmid_2025.04, SQK-RBK114-96",
           "chemistry": "DNA_R10.4.1", "flowcells": a.flowcells,
           "keep_unclassified": a.keep_unclassified,
           "per_flowcell": summary, "manifest": a.out,
           "note": ("Labels are Dorado's own per-barcode assignment, so results "
                    "against them are agreement rather than accuracy, exactly as "
                    "for the DRB004 data.")}
    out = a.report or a.out.replace(".npz", "_report.json")
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=2, default=str)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
