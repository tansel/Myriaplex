#!/usr/bin/env python3
"""What does RNA004 signal look like, and where does the barcode sit?

Three questions, answered from one POD5 file and whatever per-barcode BAMs have
downloaded so far, before committing to the full fetch.

  sample rate  RNA002 in this project is 3012 Hz and the analysis window is
               8192 samples from sample 1000. If RNA004 runs faster the same
               barcode occupies more samples and starts later, so the window
               cannot carry over. Getting this wrong once gave 0.073 training
               accuracy against 0.730, so it is worth an hour.
  labels       do the read identifiers in the per-barcode BAMs actually appear
               in the POD5, and in what proportion?
  separability where in the signal do barcodes differ? Scanned cheaply, by
               measuring how much of the variance at each offset is between
               barcodes rather than within them, which needs no training.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np


def read_labels(bam_dir, max_per_bc=4000):
    """read_id to barcode, from the per-barcode directory names."""
    import pysam
    labels = {}
    for d in sorted(glob.glob(os.path.join(bam_dir, "*"))):
        if not os.path.isdir(d):
            continue
        bc = os.path.basename(d)
        if not bc.startswith("barcode"):
            continue
        for f in glob.glob(os.path.join(d, "*.bam")):
            n = 0
            with pysam.AlignmentFile(f, "rb", check_sq=False) as fh:
                for rec in fh:
                    labels[rec.query_name] = int(bc.replace("barcode", ""))
                    n += 1
                    if n >= max_per_bc:
                        break
            print(f"    {bc}: {n:,} read ids")
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod5", required=True)
    ap.add_argument("--bam-dir", help="per-barcode BAM directories")
    ap.add_argument("--labels", help="cached read_id/barcode TSV from "
                                     "build_drb004_labels.py, much faster")
    ap.add_argument("--max-reads", type=int, default=6000)
    ap.add_argument("--out", default="results/rna004_inspection.json")
    args = ap.parse_args()

    import pod5

    print("=== signal properties ===")
    rec = {"experiment": "rna004_inspection"}
    with pod5.Reader(args.pod5) as r:
        n_total = r.num_reads
        rates, lens = [], []
        for i, rd in enumerate(r.reads()):
            rates.append(rd.run_info.sample_rate)
            lens.append(rd.num_samples)
            if i >= 200:
                break
        ri = next(iter(r.reads())).run_info
    print(f"  reads in this file: {n_total:,}")
    print(f"  sample rate: {sorted(set(rates))} Hz")
    print(f"  read length, samples: median {int(np.median(lens)):,}, "
          f"10th pct {int(np.percentile(lens,10)):,}")
    sr = rates[0]
    rec.update(sample_rate=int(sr), n_reads_in_file=int(n_total),
               median_samples=int(np.median(lens)))

    # Two ways to carry the window across, and they disagree, so compute both
    # and let the scan below decide.
    #
    # Scaling by time is wrong. A barcode is a fixed number of bases, not a
    # fixed duration, and RNA004 translocates faster: WarpDemuX names its
    # configs rna002_70bps and rna004_130bps. What stays constant is bases, so
    # the right conversion is samples per base, which is rate divided by speed.
    # Time scaling would make the window longer; bases scaling makes it shorter,
    # and the second is the one with a mechanism behind it.
    old_sr, old_skip, old_win, old_bps = 3012, 1000, 8192, 70
    new_bps = 130
    spb_old, spb_new = old_sr / old_bps, sr / new_bps
    by_time = int(old_win * sr / old_sr)
    by_bases = int(old_win * spb_new / spb_old)
    print(f"\n  RNA002 here: {old_sr} Hz at {old_bps} bases/s = "
          f"{spb_old:.1f} samples per base")
    print(f"  RNA004 this file: {int(sr)} Hz at ~{new_bps} bases/s = "
          f"{spb_new:.1f} samples per base")
    print(f"  window {old_win:,} samples covers {old_win/spb_old:.0f} bases")
    print(f"  same bases in RNA004: {by_bases:,} samples   "
          f"(scaling by time instead would say {by_time:,}, which is wrong)")
    rec["samples_per_base_rna002"] = round(spb_old, 2)
    rec["samples_per_base_rna004"] = round(spb_new, 2)
    rec["window_by_bases"] = by_bases
    rec["window_by_time"] = by_time
    rec["equivalent_skip"] = int(old_skip * spb_new / spb_old)
    # Scan generously: take the larger candidate so the scan can see past the
    # barcode rather than being cropped to a guess.
    rec["equivalent_window"] = max(by_bases, by_time)

    print("\n=== labels ===")
    if args.labels:
        labels = {}
        with open(args.labels) as fh:
            for line in fh:
                rid, bc = line.rstrip("\n").split("\t")
                labels[rid] = int(bc)
        print(f"    loaded {len(labels):,} from {os.path.basename(args.labels)}")
    else:
        labels = read_labels(args.bam_dir)
    print(f"  {len(labels):,} labelled read ids across "
          f"{len(set(labels.values()))} barcodes")

    print("\n=== joining labels to signal ===")
    sigs = defaultdict(list)
    hit = 0
    with pod5.Reader(args.pod5) as r:
        for rd in r.reads():
            rid = str(rd.read_id)
            bc = labels.get(rid)
            if bc is None or bc == 0:
                continue  # 0 is Dorado's unclassified, not a barcode
            hit += 1
            s = rd.signal
            if len(s) >= rec["equivalent_skip"] + rec["equivalent_window"]:
                sigs[bc].append(s[: rec["equivalent_skip"] + rec["equivalent_window"]])
            if hit >= args.max_reads:
                break
    print(f"  {hit:,} of the labelled reads found in this POD5")
    for bc in sorted(sigs):
        print(f"    barcode{bc:02d}: {len(sigs[bc]):,} usable")
    rec["labelled_reads_matched"] = hit
    rec["per_barcode_matched"] = {int(k): len(v) for k, v in sigs.items()}

    if sum(len(v) for v in sigs.values()) < 200 or len(sigs) < 2:
        print("\n  Too few matched reads to scan for separability. The POD5 files "
              "and the BAMs may cover different parts of the run.")
        json.dump(rec, open(args.out, "w"), indent=2)
        return

    print("\n=== where do the barcodes differ? ===")
    print("  Between-class variance as a share of total, per 500-sample block.")
    print("  Higher means the barcodes are more distinguishable there.")
    block = 500
    span = rec["equivalent_skip"] + rec["equivalent_window"]
    rows = []
    for start in range(0, span - block, block):
        per_bc_means, all_vals = [], []
        for bc, arr in sigs.items():
            m = np.array([np.median(a[start:start + block]) for a in arr[:400]])
            if m.size:
                per_bc_means.append(m)
                all_vals.append(m)
        if len(per_bc_means) < 2:
            continue
        allv = np.concatenate(all_vals)
        grand = allv.mean()
        between = sum(len(m) * (m.mean() - grand) ** 2 for m in per_bc_means)
        within = sum(((m - m.mean()) ** 2).sum() for m in per_bc_means)
        frac = between / (between + within) if (between + within) else 0.0
        rows.append((start, frac))
    rows.sort(key=lambda r: -r[1])
    print(f"  {'offset':>8}{'between-class share':>22}")
    for start, frac in rows[:8]:
        print(f"  {start:>8,}{frac:>22.4f}")
    best = rows[0][0] if rows else None
    print(f"\n  most discriminative block starts near sample {best:,}"
          if best is not None else "  no signal")
    rec["separability_by_offset"] = [{"offset": int(s), "between_class_share": round(f, 5)}
                                     for s, f in sorted(rows)]
    rec["most_discriminative_offset"] = int(best) if best is not None else None
    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
