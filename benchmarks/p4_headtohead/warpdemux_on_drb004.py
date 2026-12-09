"""Can WarpDemuX's RNA004 models read Oxford Nanopore's SQK-DRB004-24 barcodes?

WarpDemuX ships RNA004 models, which makes it the second candidate for reading
this kit and so a genuine threat to the claim that nothing outside Oxford
Nanopore can. Its vocabulary has to be read off the model rather than assumed:
the four-barcode RNA004 models cover barcodes 3, 4, 5 and 7, and `WDX10_rna004`
carries no restriction and emits columns p03 to p12. On a library of barcodes 1
to 4, that puts two of the four barcodes inside its vocabulary and two outside.

Those two groups are scored separately, because calling an out-of-vocabulary
read wrongly and calling an in-vocabulary read wrongly mean different things,
and because a tool that declines a read it was never trained for is behaving
correctly rather than failing.

Three numbers matter and they are reported separately rather than folded into
one accuracy: how often it finds an adapter at all, how often it declines what
it does find, and whether it is right about the rest.
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def git_commit() -> str:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                           text=True, check=False).stdout.strip() or "unknown"
        d = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                           text=True, check=False).stdout.strip()
        return c + ("-dirty" if d else "")
    except Exception:
        return "unknown"


def read_csv_gz(paths: list[str], cols: list[str]) -> dict:
    out = {}
    for f in paths:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            hdr = next(fh).lstrip("#").rstrip("\n").split(",")
            idx = [hdr.index(c) for c in cols]
            for line in fh:
                p = line.rstrip("\n").split(",")
                out[p[idx[0]]] = tuple(p[i] for i in idx[1:])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="warpdemux_* output folder")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--read-ids", required=True)
    ap.add_argument("--model", default="WDX10_rna004_v1_0")
    ap.add_argument("--in-vocab", default="3,4",
                    help="barcodes of this library that the model covers")
    ap.add_argument("--cpu", default="Intel i7, 8 cores")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = args.run_dir.rstrip("/") + "/"
    lab = {}
    with open(args.labels, encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                lab[p[0]] = p[1]
    with open(args.read_ids, newline="", encoding="utf-8") as fh:
        want = {r["read_id"] for r in csv.DictReader(fh)}

    pred = read_csv_gz(sorted(glob.glob(d + "predictions/*.csv.gz")),
                       ["read_id", "predicted_barcode", "confidence_score"])
    failed = read_csv_gz(sorted(glob.glob(d + "failed_reads/*.csv.gz")),
                         ["read_id"])
    shared = [r for r in want if r in lab]
    n_pred = sum(1 for r in shared if r in pred)
    n_fail = sum(1 for r in shared if r in failed)
    print(f"  shared read set: {len(shared):,}")
    print(f"  adapter found on {n_pred:,}, adapter detection failed on {n_fail:,}")

    invocab = set(args.in_vocab.split(","))
    groups = {}
    for name, keep in (("in_vocabulary", invocab),
                       ("out_of_vocabulary", set(lab[r] for r in shared) - invocab)):
        sub = [r for r in shared if lab[r] in keep]
        got = [r for r in sub if r in pred]
        called = [r for r in got if pred[r][0] != "-1"]
        right = sum(1 for r in called if pred[r][0].lstrip("0") == lab[r])
        g = {
            "barcodes": sorted(keep),
            "n_reads": len(sub),
            "n_adapter_found": len(got),
            "adapter_rate": round(len(got) / len(sub), 5) if sub else 0.0,
            "n_called": len(called),
            "n_declined": len(got) - len(called),
            "decline_rate_of_found": round((len(got) - len(called)) / len(got), 5) if got else 0.0,
            "n_correct": right,
            "agreement_on_called": round(right / len(called), 5) if called else None,
            "end_to_end": round(right / len(sub), 5) if sub else None,
            "call_distribution": dict(Counter(pred[r][0] for r in called).most_common(8)),
        }
        groups[name] = g
        print(f"\n  {name}, barcodes {sorted(keep)}: {len(sub):,} reads")
        print(f"    adapter found {len(got):,} ({100*g['adapter_rate']:.1f}%), "
              f"of those declined {g['n_declined']:,} "
              f"({100*g['decline_rate_of_found']:.1f}%)")
        if called:
            print(f"    called {len(called):,}, correct {right:,}, "
                  f"agreement {g['agreement_on_called']}")
            print(f"    called them: {g['call_distribution']}")

    rec = {
        "experiment": "warpdemux_on_drb004",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "hardware": {"cpu": args.cpu, "note": "WarpDemuX has no CUDA path"},
        "config": vars(args),
        "model": args.model,
        "model_vocabulary": "p03 to p12, read from the prediction columns",
        "n_shared_reads": len(shared),
        "n_adapter_found": n_pred,
        "n_adapter_failed": n_fail,
        "groups": groups,
        "per_read_predictions": d + "predictions/",
        "note": ("Agreement with Dorado, not accuracy. Declining a read whose "
                 "barcode the model does not carry is correct behaviour, so "
                 "the decline rate is reported beside the agreement rather "
                 "than folded into it."),
    }
    Path(args.out).write_text(json.dumps(rec, indent=2, default=str),
                              encoding="utf-8")
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
