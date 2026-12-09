#!/usr/bin/env python3
"""Choose the RNA004 analysis window from the scan, and print it as skip:window.

Selection is on validation EER, which is what the scan measures. Prints the full
table to stderr so the choice is visible in the log, and only the answer to
stdout so the calling script can read it.

If nothing learned, that is the answer and it says so rather than returning the
least bad arm. A window that cannot learn is the failure this scan exists to
catch: the RNA002 equivalent sat at 0.073 training accuracy against 0.730 for
the corrected window.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--min-train-acc", type=float, default=0.40,
                    help="below this the arm did not learn the task")
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(args.pattern)):
        d = json.load(open(f))
        tag = (d.get("config") or {}).get("tag") or os.path.basename(f)
        m = re.search(r"s(\d+)_w(\d+)", tag)
        if not m:
            continue
        hist = (d.get("result") or {}).get("history") or d.get("history") or []
        if not hist:
            continue
        last = hist[-1]
        eers = [h.get("val_eer") for h in hist if h.get("val_eer") is not None]
        rows.append({
            "skip": int(m.group(1)), "window": int(m.group(2)),
            "train_acc": last.get("train_acc"),
            "val_eer": min(eers) if eers else None,
            "file": f,
        })

    if not rows:
        print("no scan records matched", file=sys.stderr)
        return 1

    print(f"{'skip':>7}{'window':>8}{'train acc':>11}{'best val EER':>14}",
          file=sys.stderr)
    for r in sorted(rows, key=lambda r: (r["val_eer"] is None, r["val_eer"] or 9)):
        acc = r["train_acc"]
        eer = r["val_eer"]
        print(f"{r['skip']:>7}{r['window']:>8}"
              f"{acc if acc is not None else float('nan'):>11.4f}"
              f"{eer if eer is not None else float('nan'):>14.4f}",
              file=sys.stderr)

    ok = [r for r in rows
          if r["val_eer"] is not None
          and (r["train_acc"] or 0) >= args.min_train_acc]
    if not ok:
        print(f"\nNo window learned the task: every arm sat below "
              f"{args.min_train_acc:.2f} training accuracy. That is a result, "
              f"not a selection problem. Either the barcode is not where the "
              f"variance scan put it, or RNA004 needs preprocessing changes "
              f"beyond the window.", file=sys.stderr)
        return 2

    best = min(ok, key=lambda r: r["val_eer"])
    print(f"\nchosen skip {best['skip']} window {best['window']} "
          f"at val EER {best['val_eer']:.4f}", file=sys.stderr)
    print(f"{best['skip']}:{best['window']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
