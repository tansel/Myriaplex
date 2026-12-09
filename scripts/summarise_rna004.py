#!/usr/bin/env python3
"""Gather the RNA004 analysis into one record.

The question the paper needs answered is not whether we beat Dorado, which
these data cannot show, but whether the method transfers to current chemistry
and an official barcode kit at all, and whether run-to-run variation behaves the
way it did on RNA002.
"""

from __future__ import annotations

import glob
import json
import os
import re
import statistics as st
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    rec = {"experiment": "rna004_analysis",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "chemistry": "RNA004", "kit": "SQK-DRB004-24",
           "labels": "Dorado demultiplexing calls, not independent ground truth",
           "caveat": ("Every barcode in a flow cell carries the same biological "
                      "sample, so no external check on a barcode call is "
                      "possible. Accuracy here means agreement with Dorado.")}

    scan = []
    for f in sorted(glob.glob(f"{ROOT}/results/p2_train_*rna004_scan_*.json")):
        d = json.load(open(f))
        tag = (d.get("config") or {}).get("tag") or os.path.basename(f)
        m = re.search(r"s(\d+)_w(\d+)", tag)
        hist = (d.get("result") or {}).get("history") or []
        if not m or not hist:
            continue
        eers = [h.get("val_eer") for h in hist if h.get("val_eer") is not None]
        scan.append({"skip": int(m.group(1)), "window": int(m.group(2)),
                     "train_acc": hist[-1].get("train_acc"),
                     "best_val_eer": min(eers) if eers else None})
    rec["window_scan"] = sorted(scan, key=lambda r: (r["skip"], r["window"]))
    if scan:
        print(f"{'skip':>7}{'window':>8}{'train acc':>11}{'val EER':>10}")
        for r in rec["window_scan"]:
            print(f"{r['skip']:>7}{r['window']:>8}"
                  f"{r['train_acc'] or 0:>11.4f}{r['best_val_eer'] or 0:>10.4f}")

    full = []
    for f in sorted(glob.glob(f"{ROOT}/results/p2_train_*rna004_full_seed*.json")):
        d = json.load(open(f))
        hist = (d.get("result") or {}).get("history") or []
        eers = [h.get("val_eer") for h in hist if h.get("val_eer") is not None]
        full.append({"seed": d.get("seed"),
                     "train_acc": hist[-1].get("train_acc") if hist else None,
                     "best_val_eer": min(eers) if eers else None})
    rec["full_training"] = full
    if full:
        e = [r["best_val_eer"] for r in full if r["best_val_eer"] is not None]
        if e:
            print(f"\nfull training, {len(e)} seeds: val EER "
                  f"{st.mean(e):.4f}" + (f" +/- {st.stdev(e):.4f}" if len(e) > 1 else ""))
            rec["val_eer_mean"] = round(st.mean(e), 5)
            rec["val_eer_sd"] = round(st.stdev(e), 5) if len(e) > 1 else None

    idx = []
    for f in sorted(glob.glob(f"{ROOT}/results/p3_index_*rna004*.json")):
        d = json.load(open(f))
        k = d.get("k_sweep", {})
        best = k.get("0") or (list(k.values())[-1] if k else {})
        fc = (best or {}).get("at_full_coverage", {})
        idx.append({"seed": d.get("seed"),
                    "accuracy": fc.get("accuracy_on_assigned"),
                    "auroc_in_vs_out": (d.get("open_set") or {}).get("auroc_in_vs_out")})
    rec["index"] = idx
    if idx:
        a = [r["accuracy"] for r in idx if r["accuracy"] is not None]
        if a:
            print(f"cross-run agreement with Dorado: {st.mean(a):.4f}"
                  + (f" +/- {st.stdev(a):.4f}" if len(a) > 1 else "")
                  + f" over {len(a)} seeds")
            rec["agreement_mean"] = round(st.mean(a), 5)

    out = f"{ROOT}/results/rna004_analysis.json"
    json.dump(rec, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
