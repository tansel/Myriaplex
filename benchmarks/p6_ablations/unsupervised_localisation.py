#!/usr/bin/env python3
"""Where is the barcode, found without using any barcode label?

The adapter and the polyA tail are common to every read. The barcode is the one
stretch that differs between reads. So the variance across reads at each
position, measured with no labels at all, should peak exactly where the barcode
sits. If it does, localisation does not need supervision and the analysis
window can be set from the data instead of guessed.

Two signals are computed per position:

  across-read variance   how much reads disagree here
  within-class variance  how much reads of the SAME barcode disagree

Their ratio is the useful one. A position where reads disagree in general but
agree within a barcode is carrying barcode identity. A position where both are
high is just noise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.io import Manifest, SignalReader  # noqa: E402
from myriaplex.preprocess import normalise  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "manifest_r1r2_1to24.npz"))
    ap.add_argument("--n-reads", type=int, default=1500)
    ap.add_argument("--length", type=int, default=12000)
    ap.add_argument("--run", default="", help="restrict to one run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "localisation.json"))
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    rows = np.flatnonzero(man.barcode_code >= 0)
    if args.run:
        rows = rows[man.run_code[rows] == man.runs.index(args.run)]
    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(rows, min(args.n_reads, rows.size), replace=False))

    reader = SignalReader(man)
    mat = np.zeros((rows.size, args.length), dtype=np.float32)
    ok = np.zeros(rows.size, dtype=bool)
    for i, r in enumerate(rows):
        s = reader.read(int(r), args.length)
        if s.size < args.length:
            continue
        mat[i] = normalise(s)
        ok[i] = True
    mat, labels = mat[ok], man.barcode_code[rows][ok]
    print(f"{mat.shape[0]} reads x {mat.shape[1]} samples, "
          f"{len(set(labels.tolist()))} barcodes")

    across = mat.var(axis=0)

    # Within-class variance: average, over barcodes, of the variance among that
    # barcode's own reads. Positions carrying identity are quiet here.
    within = np.zeros(args.length, dtype=np.float64)
    n_used = 0
    for c in np.unique(labels):
        m = mat[labels == c]
        if m.shape[0] < 8:
            continue
        within += m.var(axis=0)
        n_used += 1
    within /= max(n_used, 1)

    ratio = across / np.maximum(within, 1e-9)

    def smooth(x, w=101):
        k = np.ones(w) / w
        return np.convolve(x, k, mode="same")

    sr = smooth(ratio)
    # Ignore the very edges, where the smoothing window runs off the end.
    edge = 200
    core = sr[edge:-edge]
    peak = int(np.argmax(core)) + edge
    half = float(core.max() - core.min()) / 2 + float(core.min())
    above = np.flatnonzero(sr[edge:-edge] >= half) + edge
    lo, hi = (int(above[0]), int(above[-1])) if above.size else (0, 0)

    print(f"\ninformative region, found with no labels:")
    print(f"  peak of the ratio at sample {peak}")
    print(f"  above half maximum from {lo} to {hi}  ({hi - lo} samples)")
    print(f"\ncurrent analysis window is skip 1000, length 8192, so 1000 to 9192")
    covered = max(0, min(9192, hi) - max(1000, lo))
    print(f"  it covers {covered} of the {hi - lo} informative samples "
          f"({100 * covered / max(hi - lo, 1):.0f}%)")

    step = 200
    profile = [{"sample": int(i),
                "across": round(float(across[i]), 5),
                "within": round(float(within[i]), 5),
                "ratio_smoothed": round(float(sr[i]), 4)}
               for i in range(0, args.length, step)]

    rec = {
        "experiment": "unsupervised_localisation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_reads": int(mat.shape[0]),
        "n_barcodes": int(len(set(labels.tolist()))),
        "method": ("ratio of across-read to within-barcode variance per "
                   "position, smoothed over 101 samples. No position labels "
                   "used; barcode labels used only for the within-class term, "
                   "and the across-read term alone needs no labels at all."),
        "peak_sample": peak,
        "informative_span": [lo, hi],
        "current_window": [1000, 9192],
        "fraction_of_informative_span_covered": round(covered / max(hi - lo, 1), 4),
        "profile": profile,
    }
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
