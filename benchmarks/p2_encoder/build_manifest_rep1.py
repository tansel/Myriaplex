#!/usr/bin/env python3
"""Build a manifest from DeePlexiCon replicate 1 on the campus box.

Four sequencing runs, each pooling a different quarter of a 96 barcode design,
with per-read ground truth in the binned tables.

One structural fact drives everything downstream: a barcode number is only
meaningful inside its own run, and the four runs cover disjoint ranges. So
barcodes are namespaced by run here, and a cross-run split necessarily puts
unseen barcodes in the test set. That makes this an enrolment style test rather
than a closed-set one. It is still the right Phase 2 check, because Phase 2
asks whether the embedding space separates barcodes at all, and verification
does not require the test barcodes to have been trained on.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.io import build_manifest, load_label_map  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DPX = "/media/tansel/PHEAVEN2/Dev/nanopore/James/deeplexicon"

# run id -> (barcode range, label file, read directory relative to the data base)
RUNS = {
    "GNXM190404": ("1to24", "SCBC_training_1to24_GNXM190404.binned.tsv",
                   "GNXM190404"),
    "GNXM192405": ("25to48", "SCBC_training_25to48_GNXM192405.binned.tsv",
                   "GNXM192405"),
    "GNXM194412": ("49to72", "SCBC_training_49to72_GNXM194412.binned.tsv",
                   os.path.join("GNXM194412", "SCBC_training_49to72",
                                "20210804_0149_X2_FAQ59570_407ae66b", "fast5_pass")),
    "GNXM195413": ("73to96", "SCBC_training_73to96_GNXM195413.binned.tsv",
                   "GNXM195413"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "manifest_rep1.npz"))
    ap.add_argument("--max-reads", type=int, default=None,
                    help="cap reads per file, for a quick check")
    ap.add_argument("--runs", default="", help="comma separated subset of run ids")
    ap.add_argument("--data-base", default=os.path.join(DPX, "eva", "data"),
                    help="where the run read directories live")
    ap.add_argument("--label-base", default=os.path.join(DPX, "Eva96Barcodes", "label"),
                    help="where the binned label tables live")
    args = ap.parse_args()

    wanted = ([r.strip() for r in args.runs.split(",") if r.strip()]
              or list(RUNS))

    sources, label_stats = [], {}
    for run_id in wanted:
        rng, label_file, rel_dir = RUNS[run_id]
        read_dir = os.path.join(args.data_base, rel_dir)
        # Staging flattens the nested run directories, so accept either the
        # original layout or a flat <base>/<run_id> copy.
        if not os.path.isdir(read_dir):
            flat = os.path.join(args.data_base, run_id)
            if os.path.isdir(flat):
                read_dir = flat
        lpath = os.path.join(args.label_base, label_file)
        if not os.path.exists(lpath):
            print(f"  MISSING label file for {run_id}: {lpath}", flush=True)
            continue
        if not os.path.isdir(read_dir):
            print(f"  MISSING read directory for {run_id}: {read_dir}", flush=True)
            continue

        # Namespaced by barcode range, not by run. Within replicate 1 the two
        # are equivalent because each run covers its own range, but replicate 2
        # repeats the same ranges on different flow cells, and the classes only
        # line up across replicates if both name them the same way. Naming
        # these after the run would silently make every replicate 2 barcode a
        # new class and destroy the comparison the second replicate exists for.
        lmap = load_label_map(lpath, id_col=0, label_col=2, prefix=f"{rng}_bc")
        n_fast5 = len(glob.glob(os.path.join(read_dir, "*.fast5")))
        label_stats[run_id] = {"range": rng, "label_rows": len(lmap),
                               "distinct_barcodes": len(set(lmap.values())),
                               "fast5_files": n_fast5, "read_dir": read_dir}
        print(f"  {run_id} [{rng}]: {len(lmap)} labels, "
              f"{len(set(lmap.values()))} barcodes, {n_fast5} fast5", flush=True)

        sources.append({
            "path": os.path.join(read_dir, "*.fast5"),
            "lab": "garvan", "chemistry": None, "run_id": run_id,
            "label_map": lmap, "max_reads": args.max_reads,
        })

    if not sources:
        sys.exit("no usable runs found")

    print(f"\nscanning {len(sources)} runs", flush=True)
    t0 = time.time()
    man, reports = build_manifest(sources)
    dt = time.time() - t0

    man.save(args.out)
    summary = man.summary()
    summary["scan_seconds"] = round(dt, 1)
    summary["label_stats"] = label_stats
    summary["labelled_fraction"] = (round(man.n_labelled / max(len(man), 1), 4))
    summary["source"] = {"data_base": args.data_base,
                         "label_base": args.label_base, "origin": DPX}
    summary["note"] = (
        "Barcodes are namespaced by range so they match the replicate 2 "
        "manifest. Within replicate 1 the four runs still cover disjoint "
        "ranges, so a cross-run split here has unseen barcodes in test and is "
        "an enrolment style evaluation. Combining this manifest with replicate "
        "2 is what allows a run to be held out with the vocabulary fixed.")
    with open(args.out.replace(".npz", "_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("label_stats",)}, indent=2, default=str))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
