#!/usr/bin/env python3
"""Figure 2: does the top-two gap beat the top score as an abstention signal?

The claim in the draft is that it does, 0.944 against 0.936 at three quarter
coverage. Both figures come from the unstrided checkpoint, and the strided model
now reaches 0.9509 at that coverage on the top score alone, above the 0.944 the
gap achieved on the old model. So the comparison as written cannot stand and has
to be recomputed.

The two signals are compared at matched coverage, which is the only fair way. An
abstention rule is a ranking of reads by confidence, and the question is which
ranking puts more of its errors in the part that gets discarded. Comparing them
at fixed thresholds instead, as the chimera analysis does, answers a different
question and cannot say which rule is better.

  top1 score    the read's similarity to its nearest reference
  top-two gap   that similarity minus the second nearest

Three seeds, because the difference being tested is small and this project has
twice had a single-seed claim reverse.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as stat
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import Manifest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COVERAGES = [1.00, 0.95, 0.90, 0.75, 0.50]


def curve(signal, correct, coverages):
    """Accuracy on the reads kept, when keeping the highest-signal fraction.

    Ties are broken by the sort, so the kept set is exactly the requested size
    and the two rules are compared over identical read counts.
    """
    order = np.argsort(-signal, kind="stable")
    out = {}
    n = len(signal)
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        kept = order[:k]
        out[f"{cov:.2f}"] = float(correct[kept].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "manifest_r1r2_1to24.npz"))
    ap.add_argument("--tags", default="hailoenv_baseline_seed0,h2h_strided_seed1,h2h_strided_seed2")
    ap.add_argument("--reference-split", default="val")
    ap.add_argument("--query-split", default="test")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "abstention_compare.json"))
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    per_seed = []
    for tag in args.tags.split(","):
        hits = sorted(glob.glob(os.path.join(ROOT, "results", f"p2_train_*{tag}_embeddings.npz")))
        if not hits:
            print(f"  no embeddings for {tag}, skipping")
            continue
        z = np.load(hits[-1], allow_pickle=True)
        ref_e = z[f"{args.reference_split}_embeddings"]
        ref_y = z[f"{args.reference_split}_labels"]
        qry_e = z[f"{args.query_split}_embeddings"]
        qry_y = z[f"{args.query_split}_labels"]

        idx = ReferenceIndex.build(ref_e, ref_y, names=man.barcodes)
        scores, order = idx.search(qry_e, top_k=min(2, len(idx)))
        names = np.array(idx.names, dtype=object)
        true = np.array([man.barcodes[c] for c in qry_y], dtype=object)
        correct = (names[order[:, 0]] == true)

        top1 = scores[:, 0]
        gap = scores[:, 0] - scores[:, 1]
        per_seed.append({
            "tag": tag, "n_queries": int(len(true)),
            "accuracy": round(float(correct.mean()), 5),
            "by_top1": curve(top1, correct, COVERAGES),
            "by_gap": curve(gap, correct, COVERAGES),
        })
        print(f"  {tag}: {len(true):,} queries, accuracy {correct.mean():.4f}")

    if not per_seed:
        sys.exit("no seeds processed")

    print(f"\n{'coverage':>9}{'by top1':>12}{'by gap':>12}{'gap - top1':>13}   seeds")
    rows = []
    for cov in COVERAGES:
        k = f"{cov:.2f}"
        a = [s["by_top1"][k] for s in per_seed]
        b = [s["by_gap"][k] for s in per_seed]
        d = [y - x for x, y in zip(a, b)]
        sd = stat.stdev(d) if len(d) > 1 else float("nan")
        wins = sum(1 for x in d if x > 0)
        print(f"{k:>9}{stat.mean(a):>12.4f}{stat.mean(b):>12.4f}"
              f"{stat.mean(d):>+13.4f}   {wins}/{len(d)}")
        rows.append({"coverage": k,
                     "by_top1_mean": round(stat.mean(a), 5),
                     "by_gap_mean": round(stat.mean(b), 5),
                     "difference_mean": round(stat.mean(d), 5),
                     "difference_sd": None if len(d) < 2 else round(sd, 5),
                     "gap_wins_in_n_seeds": wins, "n_seeds": len(d)})

    print()
    decisive = [r for r in rows if r["coverage"] != "1.00"]
    allwin = all(r["gap_wins_in_n_seeds"] == r["n_seeds"] for r in decisive)
    anywin = any(r["gap_wins_in_n_seeds"] > 0 for r in decisive)
    if allwin:
        print("  The top-two gap beats the top score at every coverage in every "
              "seed. The claim holds on the current model.")
    elif anywin:
        print("  Mixed. The gap wins at some coverages and not others, so it "
              "cannot be presented as a better rule without saying where.")
    else:
        print("  The top-two gap does not beat the top score anywhere. The claim "
              "in the draft came from the unstrided model and does not survive. "
              "Withdraw it.")

    json.dump({"experiment": "abstention_compare",
               "timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "rows": rows, "per_seed": per_seed,
               "note": ("Compared at matched coverage, which is the only fair "
                        "comparison between two abstention rules: each is a "
                        "ranking, and the question is which puts more of its "
                        "errors in the discarded fraction. The draft's 0.944 "
                        "against 0.936 came from the unstrided checkpoint.")},
              open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
