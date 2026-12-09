#!/usr/bin/env python3
"""Turn the paired timing runs into one record, with what each number covers.

The old comparison could not be defended because only one side stated what its
timing included. This records both, per repetition, along with the thermal trace
so a reader can see the card was not throttling, and refuses to present a single
figure without its spread.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def thermal(tag):
    """Peak temperature and minimum SM clock seen during a run."""
    path = f"/tmp/thermal_{tag}.csv"
    if not os.path.exists(path):
        return None
    temps, clocks, power = [], [], []
    for line in open(path):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            temps.append(float(parts[0])); clocks.append(float(parts[1]))
            power.append(float(parts[2]))
        except ValueError:
            continue
    if not temps:
        return None
    return {"peak_temp_c": max(temps), "min_sm_clock_mhz": min(clocks),
            "mean_power_w": round(st.mean(power), 1), "samples": len(temps)}


def seqtagger_reads(rep):
    """Reads processed, from SeqTagger's own stdout if it reports them."""
    p = f"/tmp/st_log_{rep}.txt"
    if not os.path.exists(p):
        return None
    txt = open(p, errors="ignore").read()
    m = re.findall(r"([\d,]+)\s+reads", txt)
    if m:
        return max(int(x.replace(",", "")) for x in m)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "paired_timing.json"))
    args = ap.parse_args()

    ours = []
    for rep in range(1, args.reps + 1):
        f = os.path.join(ROOT, "results", f"paired_timing_ours_rep{rep}.json")
        if os.path.exists(f):
            d = json.load(open(f))
            ours.append({"rep": rep, "reads": d.get("n_reads"),
                         "elapsed_s": d.get("elapsed_s"),
                         "reads_per_minute": d.get("reads_per_minute"),
                         "thermal": thermal(f"ours{rep}")})

    seq = []
    for rep in range(1, args.reps + 1):
        seq.append({"rep": rep, "reads": seqtagger_reads(rep),
                    "thermal": thermal(f"st{rep}")})

    print(f"{'tool':<12}{'rep':>4}{'reads':>10}{'reads/min':>12}"
          f"{'peak C':>8}{'min MHz':>9}")
    for r in ours:
        t = r["thermal"] or {}
        print(f"{'ours':<12}{r['rep']:>4}{r['reads'] or 0:>10,}"
              f"{r['reads_per_minute'] or 0:>12,.0f}"
              f"{t.get('peak_temp_c', 0):>8.0f}{t.get('min_sm_clock_mhz', 0):>9.0f}")

    vals = [r["reads_per_minute"] for r in ours if r.get("reads_per_minute")]
    if len(vals) > 1:
        print(f"\nours: {st.mean(vals):,.0f} +/- {st.stdev(vals):,.0f} reads/min "
              f"over {len(vals)} runs")
        spread = (max(vals) - min(vals)) / st.mean(vals) * 100
        print(f"  spread {spread:.1f}% of the mean")
        if spread > 5:
            print("  WARNING: more than 5% apart. That is what a throttling card "
                  "looked like before. Check the thermal columns.")

    peaks = [(r["thermal"] or {}).get("peak_temp_c") for r in ours + seq]
    peaks = [p for p in peaks if p]
    if peaks and max(peaks) > 85:
        print(f"\nWARNING: peak {max(peaks):.0f} C during timing. The card was "
              f"repasted to avoid exactly this; these numbers are suspect.")

    # Name the physical card. Two A4000s are in play in this project and they
    # are about to be swapped between machines, so "the A4000" is not an
    # identifier. The serial and GPU UUID make the record unambiguous.
    import subprocess
    try:
        ident = subprocess.run(
            ["nvidia-smi", "-i", "1", "--query-gpu=name,serial,uuid",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=15).stdout.strip()
    except Exception:
        ident = None

    rec = {
        "experiment": "paired_timing",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_identity": ident,
        "ours": ours, "seqtagger": seq,
        "ours_includes": ("reading pod5, windowing, normalising, embedding and "
                          "index search; excludes the one-off manifest scan and "
                          "index construction"),
        "seqtagger_includes": ("whole container invocation: image start, model "
                               "load, basecalling and barcode assignment, output "
                               "write. Wall clock as a user experiences it."),
        "comparability": ("The two inclusion criteria are NOT the same. Ours "
                          "excludes process start-up and index construction; the "
                          "SeqTagger figure includes container start and model "
                          "load. That favours ours, and the paper must say so "
                          "rather than present the ratio as if both measured the "
                          "same thing. Quoting both wall clocks is the "
                          "defensible comparison; quoting a bare ratio is not."),
        "note": ("Measured after the A4000 was repasted and returned to its 140 W "
                 "default. The previous figures were taken while the card reached "
                 "93 C and dropped to 525 MHz, and two runs differed by 7%."),
    }
    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
