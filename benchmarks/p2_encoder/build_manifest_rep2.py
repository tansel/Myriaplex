#!/usr/bin/env python3
"""Build a manifest from DeePlexiCon replicate 2, labelled through replicate 1.

Replicate 2 repeats the same four barcode ranges on different flow cells. That
is what makes it valuable: a run can be held out while the barcode vocabulary
stays fixed, which separates the two things a replicate 1 cross-run split moves
at once.

Replicate 2 ships alignments, not barcode numbers. Its PAF gives the reference
each read aligned to (a sample name like OC-95 or AlkB), and replicate 1's
binned tables give sample name to barcode number within each range. Composing
them labels replicate 2. Every alignment target in all four ranges resolves
through that key, so nothing is silently dropped.

Barcodes are namespaced by range rather than by run, so barcode 11 of
replicate 1 range 1to24 and barcode 11 of replicate 2 range 1to24 are the same
class. That shared vocabulary is the entire point.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.io import build_manifest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DPX = "/media/tansel/PHEAVEN2/Dev/nanopore/James/deeplexicon"

# barcode range -> (replicate 1 binned table, replicate 2 run, replicate 2 paf)
RANGES = {
    "1to24":  ("SCBC_training_1to24_GNXM190404.binned.tsv",
               "GNXM374544", "GNXM374544_1to24_filtered_MAPQ60.paf"),
    "25to48": ("SCBC_training_25to48_GNXM192405.binned.tsv",
               "GNXM375544", "GNXM375544_25to48_filtered_MAPQ60.paf"),
    "49to72": ("SCBC_training_49to72_GNXM194412.binned.tsv",
               "GNXM382545", "GNXM382545_49to72_filtered_MAPQ60.paf"),
    "73to96": ("SCBC_training_73to96_GNXM195413.binned.tsv",
               "GNXM385546", "GNXM385546_73to96_filtered_MAPQ60.paf"),
}


def sample_to_barcode(binned_path: str) -> dict[str, str]:
    """Sample name to barcode number, from a replicate 1 binned table."""
    out: dict[str, str] = {}
    with open(binned_path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[1] and p[2]:
                out[p[1].strip()] = p[2].strip()
    return out


def paf_labels(paf_path: str, key: dict[str, str], prefix: str):
    """Read id to namespaced barcode, plus what could not be resolved.

    A read with more than one alignment keeps the first, and any read whose
    alignments disagree is dropped rather than guessed at.
    """
    best: dict[str, str] = {}
    conflict, unresolved = set(), set()
    with open(paf_path) as fh:
        for line in fh:
            p = line.split("\t")
            if len(p) < 6:
                continue
            rid, target = p[0], p[5]
            bc = key.get(target)
            if bc is None:
                unresolved.add(target)
                continue
            label = f"{prefix}{bc}"
            if rid in best and best[rid] != label:
                conflict.add(rid)
            else:
                best.setdefault(rid, label)
    for rid in conflict:
        best.pop(rid, None)
    return best, sorted(unresolved), len(conflict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads-dir", default=os.path.join(DPX, "EvaNewBarcodes", "reads"))
    ap.add_argument("--label-dir", default=os.path.join(DPX, "EvaNewBarcodes", "label"))
    ap.add_argument("--binned-dir", default=os.path.join(DPX, "Eva96Barcodes", "label"))
    ap.add_argument("--ranges", default="", help="comma separated subset")
    ap.add_argument("--max-reads", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "manifest_rep2.npz"))
    args = ap.parse_args()

    wanted = ([r.strip() for r in args.ranges.split(",") if r.strip()]
              or list(RANGES))

    sources, stats = [], {}
    for rng in wanted:
        binned, run_id, paf = RANGES[rng]
        bpath = os.path.join(args.binned_dir, binned)
        ppath = os.path.join(args.label_dir, paf)
        blow5 = os.path.join(args.reads_dir, f"{run_id}_reads.blow5")
        for path, what in ((bpath, "binned table"), (ppath, "paf"), (blow5, "reads")):
            if not os.path.exists(path):
                print(f"  MISSING {what} for {rng}: {path}", flush=True)
                break
        else:
            key = sample_to_barcode(bpath)
            lmap, unresolved, n_conflict = paf_labels(ppath, key, prefix=f"{rng}_bc")
            stats[rng] = {
                "run": run_id,
                "samples_in_key": len(key),
                "reads_labelled": len(lmap),
                "distinct_barcodes": len(set(lmap.values())),
                "unresolved_targets": unresolved,
                "reads_dropped_for_conflicting_alignments": n_conflict,
            }
            print(f"  {rng} [{run_id}]: {len(lmap)} reads labelled, "
                  f"{len(set(lmap.values()))} barcodes, "
                  f"{n_conflict} dropped for conflicting alignments", flush=True)
            sources.append({
                "path": blow5, "lab": "garvan", "chemistry": None,
                "run_id": run_id, "label_map": lmap, "max_reads": args.max_reads,
            })

    if not sources:
        sys.exit("no usable ranges found")

    print(f"\nscanning {len(sources)} runs", flush=True)
    t0 = time.time()
    man, reports = build_manifest(sources)
    dt = time.time() - t0

    man.save(args.out)
    summary = man.summary()
    summary["scan_seconds"] = round(dt, 1)
    summary["range_stats"] = stats
    summary["labelled_fraction"] = round(man.n_labelled / max(len(man), 1), 4)
    summary["note"] = (
        "Barcodes are namespaced by range, not by run, so a class here is the "
        "same class as in the replicate 1 manifest built the same way. That is "
        "what allows a run to be held out with the vocabulary held fixed.")
    with open(args.out.replace(".npz", "_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print(json.dumps({k: v for k, v in summary.items() if k != "range_stats"},
                     indent=2, default=str))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
