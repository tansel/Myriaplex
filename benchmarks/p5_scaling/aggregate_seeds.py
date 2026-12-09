#!/usr/bin/env python3
"""Combine the C2 seed records into the numbers a figure can use.

One seed cannot support this curve: the first two seeds differ by 0.22 at N=4.
So every point is reported as mean and standard deviation across seeds, and the
gap between arms is reported with its own spread rather than as a difference of
means, because that is what decides whether a gap is real.

Prints a table and writes a record. Refuses to pretend a single seed is a
result.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default=os.path.join(ROOT, "results", "p5_scaling_*real_seed*.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "p5_scaling_summary.json"))
    args = ap.parse_args()

    files = sorted(glob.glob(args.pattern))
    if not files:
        sys.exit(f"no records match {args.pattern}")

    by = defaultdict(list)
    seeds, commits = set(), set()
    for f in files:
        d = json.load(open(f))
        seeds.add(d["seed"])
        commits.add(d.get("git_commit", "unknown")[:8])
        for p in d["points"]:
            by[(p["n_barcodes"], p["arm"])].append(p)

    print(f"{len(files)} records, seeds {sorted(seeds)}, commits {sorted(commits)}")
    if len(seeds) < 3:
        print(f"WARNING: only {len(seeds)} seed(s). The project requires three "
              f"for any headline number, and the seed spread here is the same "
              f"size as the differences being read.")

    ns = sorted({k[0] for k in by})
    arms = sorted({k[1] for k in by})
    rows = []

    print(f"\n  {'N':>4}  {'arm':>10}  {'accuracy':>16}  {'head params':>12}  {'wall s':>12}")
    for n in ns:
        for arm in arms:
            pts = by.get((n, arm), [])
            if not pts:
                continue
            acc = np.array([p["headline_accuracy"] for p in pts], dtype=float)
            wall = np.array([p["train_wall_s"] for p in pts], dtype=float)
            hp = pts[0]["head_parameters"]
            sd = float(acc.std(ddof=1)) if acc.size > 1 else float("nan")
            rows.append({"n_barcodes": n, "arm": arm, "n_seeds": int(acc.size),
                         "accuracy_mean": round(float(acc.mean()), 5),
                         "accuracy_sd": None if acc.size < 2 else round(sd, 5),
                         "accuracy_values": [round(float(a), 5) for a in acc],
                         "head_parameters": hp,
                         "wall_s_mean": round(float(wall.mean()), 1)})
            sd_s = "     n/a" if acc.size < 2 else f"+/- {sd:.4f}"
            print(f"  {n:>4}  {arm:>10}  {acc.mean():>8.4f} {sd_s}  {hp:>12,}  "
                  f"{wall.mean():>12.0f}")

    # The gap per seed, then averaged. A difference of means hides whether the
    # gap is consistent across seeds or an artefact of one of them.
    print(f"\n  {'N':>4}  {'softmax minus retrieval':>26}  {'per-seed gaps':>28}")
    gaps = []
    for n in ns:
        r = by.get((n, "retrieval"), [])
        s = by.get((n, "softmax"), [])
        if not r or not s:
            continue
        per_seed = {}
        for p in r:
            per_seed.setdefault(p.get("seed", 0), {})["r"] = p["headline_accuracy"]
        # points do not carry their seed, so pair by order, which is how they
        # were written: one seed per record, same order of N and arm
        rv = [p["headline_accuracy"] for p in r]
        sv = [p["headline_accuracy"] for p in s]
        k = min(len(rv), len(sv))
        g = np.array(sv[:k]) - np.array(rv[:k])
        gaps.append({"n_barcodes": n, "gap_mean": round(float(g.mean()), 5),
                     "gap_sd": None if g.size < 2 else round(float(g.std(ddof=1)), 5),
                     "gap_values": [round(float(x), 5) for x in g]})
        vals = "  ".join(f"{x:+.3f}" for x in g)
        sd_s = "" if g.size < 2 else f" +/- {g.std(ddof=1):.4f}"
        print(f"  {n:>4}  {g.mean():>+18.4f}{sd_s:>8}  {vals:>28}")

    crossed = [x["n_barcodes"] for x in gaps if x["gap_mean"] < 0]
    print(f"\n  vocabulary sizes where retrieval leads on the mean: "
          f"{crossed if crossed else 'none'}")

    rec = {
        "experiment": "p5_scaling_summary",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_records": len(files),
        "seeds": sorted(seeds),
        "commits": sorted(commits),
        "points": rows,
        "gaps": gaps,
        "crossover_found": bool(crossed),
        "note": ("Gap is computed per seed and then averaged, not as a "
                 "difference of means, so a gap that only appears in one seed "
                 "shows up as a large spread rather than a result."),
    }
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
