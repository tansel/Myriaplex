#!/usr/bin/env python3
"""C5: how much does a read-level split overstate the result?

Each record holds two evaluations of one set of weights. `val` is held-out reads
from the training runs, which is the number a read-level split reports. `test`
is whole runs the encoder never saw. The difference between them is the
inflation, and because the weights are identical it cannot be a training
fluctuation.

Reports per seed and across seeds, and states the direction plainly. If the
inflation turns out to be small, that is the result and it gets written that
way: the claim is that read-level splits mislead, not that they must.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default=os.path.join(
        ROOT, "results", "p2_train_*c5_paired_seed*.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "c5_protocol_summary.json"))
    args = ap.parse_args()

    files = sorted(glob.glob(args.pattern))
    if not files:
        print(f"no C5 records match {args.pattern}")
        return

    rows = []
    for f in files:
        d = json.load(open(f))
        r = d["result"]
        vs, ts = r["val"]["verification"], r["test"]["verification"]
        rows.append({
            "seed": d["seed"],
            "read_level_eer": vs["eer"],
            "held_out_run_eer": ts["eer"],
            "inflation_eer": ts["eer"] - vs["eer"],
            "read_level_n": r["val"]["n_reads"],
            "held_out_run_n": r["test"]["n_reads"],
            "read_level_mean_same": vs.get("mean_score_same"),
            "read_level_mean_diff": vs.get("mean_score_different"),
            "held_out_mean_same": ts.get("mean_score_same"),
            "held_out_mean_diff": ts.get("mean_score_different"),
            "record": os.path.basename(f),
        })

    print(f"{len(rows)} seed(s). One model per seed, evaluated two ways.\n")
    print(f"{'seed':>5}{'read-level EER':>17}{'held-out run EER':>19}{'inflation':>12}")
    for r in sorted(rows, key=lambda x: x["seed"]):
        print(f"{r['seed']:>5}{r['read_level_eer']:>17.4f}"
              f"{r['held_out_run_eer']:>19.4f}{r['inflation_eer']:>+12.4f}")

    rl = np.array([r["read_level_eer"] for r in rows], dtype=float)
    ho = np.array([r["held_out_run_eer"] for r in rows], dtype=float)
    inf = ho - rl

    def ms(a):
        return (float(a.mean()),
                float(a.std(ddof=1)) if a.size > 1 else float("nan"))

    rl_m, rl_s = ms(rl)
    ho_m, ho_s = ms(ho)
    in_m, in_s = ms(inf)

    print(f"\n{'':>5}{'mean':>17}{'sd':>19}")
    print(f"{'read':>5}{rl_m:>17.4f}{rl_s:>19.4f}")
    print(f"{'run':>5}{ho_m:>17.4f}{ho_s:>19.4f}")
    print(f"{'gap':>5}{in_m:>+17.4f}{in_s:>19.4f}")

    if len(rows) < 3:
        print(f"\nWARNING: only {len(rows)} seed(s). This project requires three "
              f"for a headline number, and C5 would be one.")

    print()
    if in_m > 0.02:
        factor = ho_m / rl_m if rl_m > 0 else float("inf")
        print(f"A read-level split reports an EER of {rl_m:.4f} where the same "
              f"weights give {ho_m:.4f} on runs they never saw, a factor of "
              f"{factor:.1f}. The read-level number overstates the method.")
    elif in_m > 0.005:
        print(f"A read-level split overstates by {in_m:.4f} EER. Real, but "
              f"modest, and it should be reported at that size rather than as a "
              f"headline.")
    elif in_m < -0.005:
        # Not the same thing as "no inflation" and it must not be printed as if
        # it were. The held-out runs scored better than held-out reads from the
        # training runs, which is backwards, and something else is driving it:
        # a difference in barcode difficulty between the two sides, or a
        # difference in how many reads each carries. Investigate before
        # reporting either number.
        print(f"The held-out runs scored BETTER than held-out reads from the "
              f"training runs, by {-in_m:.4f} EER. That is backwards and is not "
              f"evidence against inflation.")
        print(f"  Something other than the protocol differs between the two "
              f"sides. Check that both cover the same barcodes and that neither "
              f"is much smaller than the other, before either number is used.")
    else:
        print(f"No meaningful inflation: {in_m:+.4f} EER. The claim as written "
              f"is not supported by this data and should be dropped or "
              f"restated. That is a result, not a failure.")

    rec = {
        "experiment": "c5_protocol_summary",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_seeds": len(rows),
        "seeds": sorted(r["seed"] for r in rows),
        "read_level_eer_mean": round(rl_m, 5),
        "read_level_eer_sd": None if len(rows) < 2 else round(rl_s, 5),
        "held_out_run_eer_mean": round(ho_m, 5),
        "held_out_run_eer_sd": None if len(rows) < 2 else round(ho_s, 5),
        "inflation_mean": round(in_m, 5),
        "inflation_sd": None if len(rows) < 2 else round(in_s, 5),
        "per_seed": rows,
        "design": ("One model per seed. val is held-out reads from the training "
                   "runs, the estimate a read-level split reports. test is whole "
                   "runs never seen. Identical weights, so the gap cannot be a "
                   "training fluctuation."),
    }
    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
