#!/usr/bin/env python3
"""Phase 3: build the reference index, retrieve, abstain, and report the curve.

Runs on the embeddings a training run already wrote, so it needs no GPU and
takes seconds. References come from held-out reads of the training run and
queries come from the held-out run, so enrolment and querying never share a
flow cell and the numbers are cross-run throughout.

Three things come out:

  C1  precision, recall and unclassified rate as a coverage-accuracy curve
  C3  the same, as a function of how many reads enrol per barcode
  C4  AUROC for in-index against out-of-index, by holding barcodes out of the
      index while leaving their reads in the query set
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.evaluate import (auroc, classification_metrics,  # noqa: E402
                                coverage_accuracy_curve, summarise)
from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import Manifest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=10)
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        pass
    stamp = os.path.join(ROOT, "COMMIT")
    return open(stamp).read().strip() if os.path.exists(stamp) else "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True,
                    help="the *_embeddings.npz a training run wrote")
    ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "manifest_r1r2_1to24.npz"))
    ap.add_argument("--reference-split", default="val",
                    help="which saved split enrols the references")
    ap.add_argument("--query-split", default="test")
    ap.add_argument("--k-shots", default="1,2,4,8,16,32,64,0",
                    help="reads enrolled per barcode; 0 means all available")
    ap.add_argument("--n-holdout", type=int, default=6,
                    help="barcodes kept out of the index for the open-set arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-from", default="",
                    help="a p2 training record; its held-out barcodes are "
                         "reported separately, which is the enrolment claim")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    z = np.load(args.embeddings, allow_pickle=True)
    man = Manifest.load(args.manifest)

    ref_e = z[f"{args.reference_split}_embeddings"]
    ref_y = z[f"{args.reference_split}_labels"]
    qry_e = z[f"{args.query_split}_embeddings"]
    qry_y = z[f"{args.query_split}_labels"]
    ref_runs = sorted({man.runs[r] for r in z[f"{args.reference_split}_runs"].tolist()})
    qry_runs = sorted({man.runs[r] for r in z[f"{args.query_split}_runs"].tolist()})

    print(f"references: {ref_e.shape[0]} reads from {ref_runs}")
    print(f"queries:    {qry_e.shape[0]} reads from {qry_runs}")
    if set(ref_runs) & set(qry_runs):
        print("WARNING: references and queries share a run, so this is not a "
              "cross-run number.")

    shared = sorted(set(ref_y.tolist()) & set(qry_y.tolist()))
    print(f"barcodes: {len(set(ref_y.tolist()))} enrollable, "
          f"{len(set(qry_y.tolist()))} in queries, {len(shared)} shared")

    holdout = set()
    if args.holdout_from and os.path.exists(args.holdout_from):
        with open(args.holdout_from) as fh:
            holdout = set(json.load(fh)["result"].get("holdout_barcodes", []))
        print(f"held out of training: {len(holdout)} barcodes "
              + (", ".join(sorted(holdout)) if holdout else ""))

    record = {
        "phase": 3,
        "experiment": "p3_index_retrieval",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "seed": args.seed,
        "config": vars(args),
        "reference_runs": ref_runs,
        "query_runs": qry_runs,
        "cross_run": not bool(set(ref_runs) & set(qry_runs)),
        "n_references": int(ref_e.shape[0]),
        "n_queries": int(qry_e.shape[0]),
        "k_sweep": {},
    }

    # ---- C1 and C3: accuracy against how many reads enrol per barcode ----
    for k_str in args.k_shots.split(","):
        k = int(k_str)
        kk = None if k == 0 else k
        idx = ReferenceIndex.build(ref_e, ref_y, names=man.barcodes, k=kk,
                                   seed=args.seed)
        names, scores, keep = idx.assign(qry_e, threshold=-1.0)
        true = np.array([man.barcodes[c] for c in qry_y], dtype=object)
        curve = coverage_accuracy_curve(scores, names, true)
        entry = {
            "k": k if k else "all",
            "n_references": len(idx),
            "reads_per_reference_median": int(np.median(
                list(idx.n_enrolled.values()))) if idx.n_enrolled else 0,
            **summarise(names, true, scores, keep, curve),
            "curve": curve,
        }
        # Split by whether the encoder ever trained on the barcode. The
        # trained-in arm is the upper bound, the held-out arm is the enrolment
        # claim, and 1/references is the floor a coin flip would reach.
        if holdout:
            is_held = np.array([t in holdout for t in true])
            for arm, mask in (("trained_in", ~is_held), ("held_out", is_held)):
                if not mask.any():
                    continue
                entry[arm] = classification_metrics(names[mask], true[mask],
                                                    keep[mask])
                entry[arm]["random_floor"] = round(1 / max(len(idx), 1), 5)
                entry[arm]["curve"] = coverage_accuracy_curve(
                    scores[mask], names[mask], true[mask])

        record["k_sweep"][str(k)] = entry
        top = entry["at_full_coverage"]
        line = (f"  k={str(k) if k else 'all':>3}  "
                f"all {top['accuracy_on_assigned']:.4f}")
        if holdout and "held_out" in entry:
            line += (f"   trained-in {entry['trained_in']['accuracy_on_assigned']:.4f}"
                     f"   held-out {entry['held_out']['accuracy_on_assigned']:.4f}"
                     f"   floor {entry['held_out']['random_floor']:.4f}")
        print(line)

    # ---- C4: can a read whose barcode is absent be rejected? -------------
    rng = np.random.default_rng(args.seed)
    codes = np.array(shared)
    if codes.size > args.n_holdout:
        held = set(rng.choice(codes, args.n_holdout, replace=False).tolist())
        keep_ref = ~np.isin(ref_y, list(held))
        idx = ReferenceIndex.build(ref_e[keep_ref], ref_y[keep_ref],
                                   names=man.barcodes, seed=args.seed)
        _, scores, _ = idx.assign(qry_e, threshold=-1.0)
        out_of_index = np.isin(qry_y, list(held))
        record["open_set"] = {
            "n_barcodes_held_out_of_index": len(held),
            "held_out_barcodes": sorted(man.barcodes[c] for c in held),
            "n_in_index_reads": int((~out_of_index).sum()),
            "n_out_of_index_reads": int(out_of_index.sum()),
            "auroc_in_vs_out": round(auroc(scores[~out_of_index],
                                           scores[out_of_index]), 5),
            "mean_score_in_index": round(float(scores[~out_of_index].mean()), 5),
            "mean_score_out_of_index": round(float(scores[out_of_index].mean()), 5),
        }
        print(f"\nopen set: AUROC {record['open_set']['auroc_in_vs_out']:.4f} "
              f"({record['open_set']['n_out_of_index_reads']} out-of-index reads)")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = f"_{args.tag}" if args.tag else ""
    dst = os.path.join(ROOT, "results", f"p3_index_{stamp}{tag}.json")
    with open(dst, "w") as fh:
        json.dump(record, fh, indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
