#!/usr/bin/env python3
"""Figure 1 with a spread, across three seeds.

The coverage curve is the paper's headline comparison and it has been quoted
from a single seed. Tonight's other results make that untenable: the gap between
two held-out runs was 0.072 EER while an entire hyperparameter sweep spanned
0.036, so a number without a spread says less than it appears to.

Seed 0 comes from the dilation ablation's baseline arm, which used the same
config, manifest, split and epoch count and is tagged hailoenv_baseline_seed0.
Seeds 1 and 2 are tagged h2h_strided_seedN. All three are the same experiment
and are read together here.

SeqTagger's column carries no spread on purpose. It is a fixed trained model run
from a pinned image, so repeating it would produce identical rows, and a
standard deviation of zero would imply a precision that has not been measured.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

COVERAGES = [("1.00", "at_full_coverage"), ("0.95", "at_coverage_95"),
             ("0.90", "at_coverage_90"), ("0.75", "at_coverage_75"),
             ("0.50", "at_coverage_50")]

# Measured here from the author's pinned image, not taken from the publication.
SEQTAGGER = {"1.00": 0.850, "0.95": 0.894, "0.90": 0.922,
             "0.75": 0.922, "0.50": 0.935}


def curve_from(path):
    d = json.load(open(path))
    ks = d.get("k_sweep", {})
    if not ks:
        return None
    key = "0" if "0" in ks else max(ks, key=lambda x: int(x))
    sw = ks[key]
    out = {}
    for label, blk in COVERAGES:
        b = sw.get(blk)
        if b:
            out[label] = b.get("accuracy", b.get("accuracy_on_assigned"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "h2h_seed_summary.json"))
    args = ap.parse_args()

    found = {}
    for tag, seed in [("hailoenv_baseline_seed0", 0),
                      ("h2h_strided_seed1", 1), ("h2h_strided_seed2", 2)]:
        hits = sorted(glob.glob(os.path.join(ROOT, "results", f"p3_index_*{tag}.json")))
        if not hits:
            continue
        c = curve_from(hits[-1])
        if c:
            found[seed] = {"tag": tag, "record": os.path.basename(hits[-1]), "curve": c}

    if not found:
        print("no head-to-head retrieval records found")
        return

    print(f"{len(found)} seed(s): {sorted(found)}\n")
    print(f"{'coverage':>9}{'SeqTagger':>11}{'ours mean':>11}{'sd':>9}{'n':>4}   per-seed")
    rows = []
    for label, _ in COVERAGES:
        vals = [found[s]["curve"][label] for s in sorted(found)
                if label in found[s]["curve"]]
        if not vals:
            continue
        a = np.array(vals, dtype=float)
        sd = float(a.std(ddof=1)) if a.size > 1 else float("nan")
        per = "  ".join(f"{v:.4f}" for v in vals)
        sd_s = "   n/a" if a.size < 2 else f"{sd:.4f}"
        print(f"{label:>9}{SEQTAGGER[label]:>11.3f}{a.mean():>11.4f}{sd_s:>9}"
              f"{a.size:>4}   {per}")
        rows.append({"coverage": label, "seqtagger": SEQTAGGER[label],
                     "ours_mean": round(float(a.mean()), 5),
                     "ours_sd": None if a.size < 2 else round(sd, 5),
                     "ours_values": [round(float(v), 5) for v in vals],
                     "n_seeds": int(a.size)})

    if len(found) < 3:
        print(f"\nWARNING: only {len(found)} seed(s). The project requires three "
              f"for a headline number, and this is the headline.")

    # Where the two tools cross, per seed rather than on the mean, because a
    # crossover that only happens in one seed is not a crossover.
    print()
    for r in rows:
        if r["ours_sd"] is None:
            continue
        lead = [v > r["seqtagger"] for v in r["ours_values"]]
        if all(lead):
            print(f"  at coverage {r['coverage']}: we lead in all {r['n_seeds']} seeds")
        elif any(lead):
            print(f"  at coverage {r['coverage']}: we lead in {sum(lead)} of "
                  f"{r['n_seeds']} seeds, so the crossover is not established here")

    rec = {"experiment": "h2h_seed_summary",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "seeds": sorted(found),
           "records": {str(s): found[s] for s in sorted(found)},
           "rows": rows,
           "note": ("SeqTagger carries no spread because it is a fixed model "
                    "from a pinned image; repeating it would give identical "
                    "rows and a zero standard deviation would imply a precision "
                    "not measured. Seed 0 is the dilation ablation's baseline "
                    "arm, same config, manifest, split and epochs.")}
    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
