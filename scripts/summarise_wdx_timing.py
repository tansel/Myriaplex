#!/usr/bin/env python3
"""WarpDemuX against ours on CPU, with the spread and what each number covers.

The two tools are not doing the same job and the record has to say so. Ours
embeds an 8192 sample window through an 11.67M parameter encoder and searches an
index. WarpDemuX segments the adapter, builds a DTW fingerprint and runs an SVM
over 12 barcodes. Both answer "which barcode is this read", neither basecalls,
and that is what makes the comparison fair.

What it is not is a like-for-like accuracy comparison. WarpDemuX is matching
against its own 12 barcodes, which are not in our reads at all.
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


def wdx_rep(rep):
    """Reads, wall time and adapter detection rate from WarpDemuX's own output."""
    p = f"/tmp/wdx_out_{rep}.log"
    if not os.path.exists(p):
        return None
    txt = open(p, errors="ignore").read()
    out = {}
    m = re.search(r"Adapter was successfully detected in (\d+) / (\d+) reads", txt)
    if m:
        out["n_detected"], out["n_reads"] = int(m.group(1)), int(m.group(2))
        out["adapter_detection_rate"] = round(int(m.group(1)) / int(m.group(2)), 4)
    m = re.search(r"Demultiplexing took: (\d+):(\d+):(\d+)", txt)
    if m:
        h, mi, s = (int(x) for x in m.groups())
        out["elapsed_s"] = h * 3600 + mi * 60 + s
    if out.get("elapsed_s") and out.get("n_reads"):
        out["reads_per_minute"] = round(out["n_reads"] / out["elapsed_s"] * 60, 1)
    return out or None


def gpu_trace(rep):
    """Was the GPU used at all? The CPU-only claim should be checked, not assumed."""
    p = f"/tmp/wdx_gpu_{rep}.csv"
    if not os.path.exists(p):
        return None
    v = [int(x) for x in open(p) if x.strip().isdigit()]
    if not v:
        return None
    return {"samples": len(v), "max_util": max(v), "mean_util": round(st.mean(v), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "wdx_vs_ours_cpu.json"))
    args = ap.parse_args()

    wdx, ours, gpus = [], [], []
    for rep in range(1, args.reps + 1):
        w = wdx_rep(rep)
        if w:
            w["rep"] = rep
            wdx.append(w)
        g = gpu_trace(rep)
        if g:
            gpus.append(g)
        f = os.path.join(ROOT, "results", f"wdx_bench_ours_rep{rep}.json")
        if os.path.exists(f):
            d = json.load(open(f))
            ours.append({"rep": rep, "reads": d.get("n_reads"),
                         "elapsed_s": d.get("elapsed_s"),
                         "reads_per_minute": d.get("reads_per_minute")})

    print(f"{'tool':<12}{'rep':>4}{'reads':>9}{'wall s':>9}{'reads/min':>12}{'adapter':>10}")
    for w in wdx:
        print(f"{'warpdemux':<12}{w['rep']:>4}{w.get('n_reads', 0):>9,}"
              f"{w.get('elapsed_s', 0):>9}{w.get('reads_per_minute', 0):>12,.0f}"
              f"{w.get('adapter_detection_rate', 0):>10.1%}")
    for o in ours:
        print(f"{'ours':<12}{o['rep']:>4}{o.get('reads') or 0:>9,}"
              f"{o.get('elapsed_s') or 0:>9.0f}{o.get('reads_per_minute') or 0:>12,.0f}"
              f"{'n/a':>10}")

    rec = {"experiment": "wdx_vs_ours_cpu",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "cores": args.cores, "warpdemux": wdx, "ours": ours,
           "warpdemux_gpu_trace": gpus}

    wv = [w["reads_per_minute"] for w in wdx if w.get("reads_per_minute")]
    ov = [o["reads_per_minute"] for o in ours if o.get("reads_per_minute")]
    if wv and ov:
        wm, om = st.mean(wv), st.mean(ov)
        print(f"\nwarpdemux {wm:,.0f} reads/min" +
              (f" +/- {st.stdev(wv):,.0f}" if len(wv) > 1 else "") +
              f" on {args.cores} cores")
        print(f"ours      {om:,.0f} reads/min" +
              (f" +/- {st.stdev(ov):,.0f}" if len(ov) > 1 else "") +
              f" on {args.cores} cores")
        print(f"\nWarpDemuX is {wm/om:.1f} times faster than us on CPU.")
        rec["warpdemux_reads_per_minute_mean"] = round(wm, 1)
        rec["ours_reads_per_minute_mean"] = round(om, 1)
        rec["warpdemux_speedup_over_ours"] = round(wm / om, 2)

    if gpus:
        mx = max(g["max_util"] for g in gpus)
        print(f"\nGPU during WarpDemuX: peak {mx}% over {sum(g['samples'] for g in gpus)} samples")
        if mx < 5:
            print("  Confirms CPU only, which is what its source says. It cannot be")
            print("  accelerated by the card ours uses, and does not need to be.")
        else:
            print("  It touched the GPU. The CPU-only reading of its source is wrong "
                  "and the comparison needs rethinking.")

    rec["comparability"] = (
        "Same reads, same core count, same machine, interleaved. Both tools "
        "assign a barcode from raw signal without basecalling. They are not "
        "solving the same instance: WarpDemuX matches against its own 12 "
        "barcodes, which are absent from these reads, so its accuracy here is "
        "meaningless and only its speed is being measured. Its adapter "
        "detection rate is reported so a reader can see it did the work rather "
        "than rejecting reads early.")
    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
