#!/usr/bin/env python3
"""Score the three SeqTagger FASTA conditions against the binned-table truth.

The question is whether SeqTagger's vocabulary lives in barcodes.fa or in the
weights. Accuracy is reported separately for barcodes 1 to 12 and 13 to 24,
because the truncated condition removes the second group from the FASTA and the
interesting number is what happens to those reads.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_truth(path):
    truth = {}
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[2].strip():
                try:
                    truth[p[0].strip()] = int(p[2])
                except ValueError:
                    pass
    return truth


def load_calls(outdir):
    hits = glob.glob(os.path.join(outdir, "*demux.tsv.gz"))
    if not hits:
        return None
    calls = {}
    with gzip.open(hits[0], "rt") as fh:
        hdr = next(fh).rstrip("\n").split("\t")
        ci = {c: i for i, c in enumerate(hdr)}
        if "read_id" not in ci or "barcode" not in ci:
            return None
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) <= max(ci["read_id"], ci["barcode"]):
                continue
            try:
                calls[p[ci["read_id"]]] = int(p[ci["barcode"]])
            except ValueError:
                calls[p[ci["read_id"]]] = None
    return calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "seqtagger_fasta_test.json"))
    args = ap.parse_args()

    truth = load_truth(args.truth)
    print(f"truth: {len(truth):,} reads")

    rec = {"experiment": "seqtagger_fasta_extensibility",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "question": ("Does SeqTagger's vocabulary live in barcodes.fa or in "
                        "the weights? If a barcode can be added by editing the "
                        "FASTA, the claim that every competitor needs retraining "
                        "to add a barcode is false for SeqTagger."),
           "conditions": {}}

    print(f"\n{'condition':<12}{'called':>9}{'acc 1-12':>10}{'acc 13-24':>11}"
          f"{'unclassified':>14}")
    for cond in ("baseline", "truncated", "crossset"):
        calls = load_calls(f"/tmp/st_out_{cond}")
        if calls is None:
            print(f"{cond:<12}{'no output':>9}")
            rec["conditions"][cond] = {"error": "no demux output"}
            continue
        lo = hi = lo_ok = hi_ok = unc = 0
        for rid, t in truth.items():
            if rid not in calls:
                continue
            c = calls[rid]
            if c is None:
                unc += 1
            if 1 <= t <= 12:
                lo += 1; lo_ok += int(c == t)
            elif 13 <= t <= 24:
                hi += 1; hi_ok += int(c == t)
        a_lo = lo_ok / lo if lo else float("nan")
        a_hi = hi_ok / hi if hi else float("nan")
        n = sum(1 for r in truth if r in calls)
        print(f"{cond:<12}{n:>9,}{a_lo:>10.4f}{a_hi:>11.4f}{unc/max(n,1):>13.1%}")
        rec["conditions"][cond] = {
            "n_scored": n, "accuracy_bc1_12": round(a_lo, 5),
            "accuracy_bc13_24": round(a_hi, 5),
            "unclassified_rate": round(unc / max(n, 1), 5),
            "n_bc1_12": lo, "n_bc13_24": hi}

    b = rec["conditions"].get("baseline", {})
    t = rec["conditions"].get("truncated", {})
    c = rec["conditions"].get("crossset", {})
    print()
    if b.get("accuracy_bc1_12") and t.get("accuracy_bc1_12"):
        if t["accuracy_bc13_24"] < 0.1 <= t["accuracy_bc1_12"]:
            print("  The FASTA controls the vocabulary: cutting it to 1-12 left "
                  "those barcodes working and stopped 13-24 being assigned.")
            rec["fasta_controls_vocabulary"] = True
        else:
            print("  Truncating the FASTA did not behave as expected; the "
                  "vocabulary may not be FASTA-driven. Read the logs before "
                  "concluding anything.")
            rec["fasta_controls_vocabulary"] = False
    # A condition that scored nothing is a failed run, not a result. The first
    # version of this concluded "the claim stands" from a NaN produced by a
    # crashed container, which happened to be the answer that favoured us.
    if c.get("n_scored", 0) == 0:
        print("\n  INCONCLUSIVE: the crossset condition assigned zero reads, so it")
        print("  measured nothing. Zero out of hundreds of thousands is a hard")
        print("  incompatibility rather than poor performance, and the likely cause")
        print("  is that the two designs differ in length, 20 nt for BC against")
        print("  37 nt for SCBC, so the model was never given a comparable target.")
        print("  Nothing here says whether a novel barcode of the same design could")
        print("  be added by editing the FASTA. Do not claim it either way.")
        rec["seqtagger_vocabulary_is_open"] = None
        rec["crossset_inconclusive"] = (
            "zero reads assigned; the b04 and b96 barcode designs differ in "
            "length so the condition tested compatibility, not extensibility")
    elif c.get("accuracy_bc1_12") is not None and b.get("accuracy_bc1_12"):
        ratio = c["accuracy_bc1_12"] / b["accuracy_bc1_12"] if b["accuracy_bc1_12"] else 0
        print(f"\n  DECISIVE: b04 weights with the b96 FASTA reach "
              f"{c['accuracy_bc1_12']:.4f} on barcodes 1-12 against the "
              f"baseline's {b['accuracy_bc1_12']:.4f} ({ratio:.0%} of it).")
        if ratio > 0.8:
            print("  A model trained on four different barcodes demultiplexes "
                  "these from the FASTA alone. SeqTagger's vocabulary is open, "
                  "and the paper must drop the claim that every competitor "
                  "needs retraining to add a barcode.")
            rec["seqtagger_vocabulary_is_open"] = True
        else:
            print("  The weights are specific to the barcode set they were "
                  "trained on. Editing the FASTA is not enough, so adding a "
                  "barcode does require retraining and the claim stands.")
            rec["seqtagger_vocabulary_is_open"] = False

    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
