#!/usr/bin/env python3
"""Do the reads we get wrong look like chimeras?

Incorrect ligation leaves some reads carrying two barcodes. Our encoder pools
the whole window into one embedding, so such a read should land between two
class centroids: high similarity to both, and a small gap between the top two
scores. The label says one barcode, so we are scored wrong whichever we pick.

The sharp prediction, and the reason this is worth measuring rather than
assuming: if a read carries barcodes A and B and is labelled A, then when we
answer B the true label A should still be ranked second. So among errors, the
true barcode should appear in the top two far more often than chance, and those
errors should show a smaller top-two gap than correct calls.

If that holds, two things follow. Part of the measured error is mislabelled
biology rather than model failure, and a near-tie between the top two scores
becomes a chimera detector, which a sequence-space demultiplexer cannot easily
offer because it must pick one barcode to report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import Manifest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--reference-split", default="val")
    ap.add_argument("--query-split", default="test")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "chimera_signature.json"))
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    z = np.load(args.embeddings, allow_pickle=True)
    ref_e, ref_y = z[f"{args.reference_split}_embeddings"], z[f"{args.reference_split}_labels"]
    qry_e, qry_y = z[f"{args.query_split}_embeddings"], z[f"{args.query_split}_labels"]

    idx = ReferenceIndex.build(ref_e, ref_y, names=man.barcodes)
    n_ref = len(idx)
    scores, order = idx.search(qry_e, top_k=min(3, n_ref))
    names = np.array(idx.names, dtype=object)

    top1 = names[order[:, 0]]
    top2 = names[order[:, 1]]
    gap = scores[:, 0] - scores[:, 1]
    true = np.array([man.barcodes[c] for c in qry_y], dtype=object)

    correct = top1 == true
    n = len(true)
    print(f"queries {n}, references {n_ref}, accuracy {pct(correct.mean())}")

    # The signature: among errors, is the true barcode the runner-up?
    err = ~correct
    true_is_second = (top2 == true) & err
    chance = 1.0 / max(n_ref - 1, 1)
    observed = true_is_second.sum() / max(err.sum(), 1)

    print(f"\nerrors: {err.sum()} reads")
    print(f"  true barcode ranked second: {true_is_second.sum()} "
          f"({pct(observed)})")
    print(f"  chance if errors were random: {pct(chance)}")
    print(f"  enrichment over chance: {observed / chance:.1f}x")

    print(f"\ntop-two score gap")
    print(f"  correct calls: median {np.median(gap[correct]):.4f}")
    print(f"  errors:        median {np.median(gap[err]):.4f}")
    if true_is_second.any():
        print(f"  errors where truth is second: median {np.median(gap[true_is_second]):.4f}")
    other_err = err & ~true_is_second
    if other_err.any():
        print(f"  other errors:  median {np.median(gap[other_err]):.4f}")

    # If a near-tie flags chimeras, thresholding on the gap should remove errors
    # much faster than it removes correct calls.
    print(f"\nabstaining on a small top-two gap")
    print(f"  {'gap <':>8} {'reads dropped':>14} {'of which errors':>16} {'accuracy after':>15}")
    for t in (0.02, 0.05, 0.10, 0.20):
        drop = gap < t
        if drop.sum() == 0:
            continue
        share_err = err[drop].mean()
        keep = ~drop
        acc_after = correct[keep].mean() if keep.sum() else float("nan")
        print(f"  {t:>8.2f} {pct(drop.mean()):>14} {pct(share_err):>16} "
              f"{pct(acc_after):>15}")

    rec = {
        "experiment": "chimera_signature",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_queries": int(n),
        "n_references": int(n_ref),
        "accuracy": round(float(correct.mean()), 5),
        "n_errors": int(err.sum()),
        "true_ranked_second_among_errors": round(float(observed), 5),
        "chance_rate": round(float(chance), 5),
        "enrichment_over_chance": round(float(observed / chance), 2),
        "median_gap_correct": round(float(np.median(gap[correct])), 5),
        "median_gap_errors": round(float(np.median(gap[err])), 5),
        "interpretation": (
            "A read carrying two ligated barcodes should sit between two "
            "centroids, so the true barcode stays the runner-up and the "
            "top-two gap is small. Enrichment far above chance is consistent "
            "with chimeras; it is not proof, since a confusable barcode pair "
            "would look similar. Basecalling the suspect reads and checking "
            "for two barcode sequences would settle it."),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
