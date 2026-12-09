#!/usr/bin/env python3
"""The scaling curve across all three seeds, not just seed 0.

The main-text table reported the seed-0 curve while three seeds existed, and
the section already noted that N=4 ranges 0.623 to 0.942 depending on which four
barcodes are drawn. If the smallest point swings by 0.32 then the others need
their spread shown too, so this reports mean and sd at every N.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def accuracy(point):
    r = point.get("retrieval") or point.get("softmax") or {}
    fc = r.get("at_full_coverage") or {}
    return fc.get("accuracy_on_assigned")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="/tmp/allrec/p5_scaling_*_real_seed*.json")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "p5_scaling_three_seed.json"))
    args = ap.parse_args()

    by_seed = {}
    for f in sorted(glob.glob(args.glob)):
        d = json.load(open(f))
        by_seed[d["seed"]] = d
    if not by_seed:
        raise SystemExit(f"no records matched {args.glob}")
    print(f"seeds: {sorted(by_seed)}")

    # (n_barcodes, arm) -> {seed: accuracy}
    table = {}
    params = {}
    for seed, d in by_seed.items():
        for p in d["points"]:
            key = (p["n_barcodes"], p["arm"])
            a = accuracy(p)
            if a is not None:
                table.setdefault(key, {})[seed] = a
            if p.get("softmax_head_parameters"):
                params[p["n_barcodes"]] = p["softmax_head_parameters"]

    ns = sorted({k[0] for k in table})
    arms = sorted({k[1] for k in table})
    print(f"\n{'N':>5} " + " ".join(f"{a:>26}" for a in arms))
    rows = []
    for n in ns:
        cells = []
        row = {"n_barcodes": n}
        for arm in arms:
            vals = [v for _, v in sorted(table.get((n, arm), {}).items())]
            if not vals:
                cells.append(f"{'':>26}"); continue
            m = st.mean(vals)
            sd = st.stdev(vals) if len(vals) > 1 else 0.0
            cells.append(f"{m:>10.3f} +/- {sd:<5.3f} ({len(vals)})")
            row[arm] = {"mean": round(m, 4),
                        "sd": round(sd, 4) if len(vals) > 1 else None,
                        "n_seeds": len(vals),
                        "values": [round(v, 4) for v in vals],
                        "range": round(max(vals) - min(vals), 4)}
        print(f"{n:>5} " + " ".join(cells))
        rows.append(row)

    print("\nspread at each N, retrieval arm (max minus min across seeds):")
    for r in rows:
        a = r.get("retrieval")
        if a:
            flag = "  <-- larger than the gap to softmax" if a["range"] > 0.1 else ""
            print(f"  N={r['n_barcodes']:>3}  range {a['range']:.3f}  "
                  f"values {a['values']}{flag}")

    json.dump({"experiment": "p5_scaling_three_seed",
               "timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "seeds": sorted(by_seed), "rows": rows,
               "note": ("The main-text table reported seed 0 alone. Reported here "
                        "as mean and sd over three seeds, with the per-seed values "
                        "kept so any point can be checked. The seed selects which "
                        "barcodes are drawn at each N, which is why the small-N "
                        "spread is large.")},
              open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
