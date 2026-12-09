#!/usr/bin/env python3
"""Manifest for ONT's DRB004-24 direct RNA release.

Different in shape from the SCBC manifests, and the difference matters. There
the signal files are already per barcode, so a fixed label per file is enough.
Here the POD5 is flat, every barcode mixed, and the assignment lives in the
basecall tree, so the label has to be attached per read.

**Barcode names are not prefixed by run here, and that is deliberate.** The
convention elsewhere in this project is to prefix, because SCBC runs cover
different barcode ranges and barcode 11 of `1to24` is a physically different
oligo from barcode 11 of `25to48`. That reasoning does not apply to this
dataset: both flow cells used the same four barcodes from the same DRB004-24
kit, so `barcode01` on one is the same reagent as `barcode01` on the other.

Prefixing them would put every barcode in exactly one run, which makes a
cross-run split impossible: every class would be unseen at test time, turning
the protocol question into the enrolment question. Use `--prefix-by-run` only if
the runs genuinely carry different barcodes.

Dorado's unclassified reads are recorded as barcode 0 by the label builder and
are dropped here by default. They are not a barcode, and including them as a
class would train the encoder to reproduce Dorado's abstentions. Keep them with
--keep-unclassified when they are the object of study, as in the rejection work.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.io import build_manifest, load_label_map  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    metavar="NAME=POD5_GLOB=LABEL_TSV",
                    help="one per flow cell, e.g. "
                         "PolyA_1=/data/raw/.../\\*.pod5=/data/labels_PolyA_1.tsv")
    ap.add_argument("--prefix-by-run", action="store_true",
                    help="namespace barcode names by run. Correct only when the "
                         "runs carry different barcodes, as SCBC ranges do. For "
                         "DRB004 both flow cells share the same four barcodes, "
                         "so prefixing would make every class unseen across a "
                         "cross-run split.")
    ap.add_argument("--keep-unclassified", action="store_true",
                    help="retain Dorado's declined reads as barcode 0")
    ap.add_argument("--max-reads-per-file", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "manifest_drb004.npz"))
    args = ap.parse_args()

    sources = []
    for spec in args.runs:
        name, glob_pat, label_path = spec.split("=", 2)
        prefix = f"{name}_bc" if args.prefix_by_run else "bc"
        lm = load_label_map(label_path, id_col=0, label_col=1, prefix=prefix)
        if not args.keep_unclassified:
            lm = {k: v for k, v in lm.items() if not v.endswith("bc0")}
        print(f"  {name}: {len(lm):,} labelled reads, "
              f"{len(set(lm.values()))} barcodes")
        sources.append({"path": glob_pat, "run_id": name, "lab": "ont_open_data",
                        "chemistry": "RNA004", "label_map": lm,
                        "max_reads": args.max_reads_per_file})

    man, reports = build_manifest(sources)
    skipped = sum(r.get("n_unlabelled_skipped", 0) for r in reports)
    print(f"\n  {len(man):,} reads across {len(man.barcodes)} barcodes "
          f"and {len(man.runs)} runs")
    print(f"  {skipped:,} reads in the POD5 had no label and were skipped")
    if len(man) == 0:
        sys.exit("no labelled reads matched the signal; check that the POD5 and "
                 "the label table come from the same flow cell")

    import collections
    runs_per_bc = collections.defaultdict(set)
    for b, r in zip(man.barcode_code, man.run_code):
        if int(b) >= 0:
            runs_per_bc[int(b)].add(int(r))
    shared = sum(1 for v in runs_per_bc.values() if len(v) >= 2)
    print(f"  {shared} of {len(runs_per_bc)} barcodes appear in two or more runs")
    if len(man.runs) > 1 and shared == 0:
        sys.exit("no barcode appears in more than one run, so a cross-run split "
                 "is impossible and every class would be unseen at test time. "
                 "If the runs share barcodes, drop --prefix-by-run.")

    man.save(args.out)
    rec = {"experiment": "manifest_drb004",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "n_reads": len(man), "barcodes": list(man.barcodes),
           "runs": list(man.runs), "unlabelled_skipped": skipped,
           "kept_unclassified": args.keep_unclassified,
           "note": ("Labels are Dorado's demultiplexing calls, not independent "
                    "ground truth. Every barcode in a flow cell carries the same "
                    "biological sample, so nothing distinguishes them but the "
                    "barcode and no external check is possible. Numbers derived "
                    "from this manifest measure agreement with Dorado.")}
    json.dump(rec, open(args.out.replace(".npz", "_summary.json"), "w"), indent=2)
    print(f"  wrote {args.out}")
    print(f"\n  {man.summary()}")


if __name__ == "__main__":
    main()
