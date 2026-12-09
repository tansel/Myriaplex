"""How reproducible is the adapter segmenter's own boundary?

The paper leaned twice on a figure of 44% of reads reproducing within 100
samples, used to argue that the adapter-crop control was limited by segmenter
jitter rather than by lost signal. That figure appears in no record and the
measurement below contradicts it, so this script exists to settle it with
something recomputable.

`segment_adapter_consensus` runs three parameter variants and reports the
fraction of them whose stop lands within `tol` of the median stop. That is
self-consistency, not accuracy against a true boundary, which is exactly what
"reproduces its own boundary" should mean.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myriaplex.io import Manifest, SignalReader
from myriaplex.segment import segment_adapter_consensus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--chemistry", default="RNA002")
    ap.add_argument("--n-reads", type=int, default=2000)
    ap.add_argument("--probe", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/segmenter_stability.json")
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    reader = SignalReader(man)
    rng = np.random.default_rng(args.seed)
    rows = rng.choice(len(man), min(args.n_reads, len(man)), replace=False)

    out = {}
    for tol in (100, 250, 500):
        confs, stops, failed = [], [], 0
        for row in rows:
            sig = reader.read(int(row), args.probe)
            try:
                res = segment_adapter_consensus(sig, args.chemistry, tol=tol)
            except Exception:
                failed += 1
                continue
            if res is None:
                failed += 1
                continue
            stops.append(res[1])
            confs.append(res[2])
        c = np.asarray(confs, dtype=float)
        out[str(tol)] = {
            "n_segmented": int(c.size),
            "n_failed": int(failed),
            "all_three_agree": round(float((c == 1.0).mean()), 4),
            "at_least_two_agree": round(float((c >= 2 / 3).mean()), 4),
            "mean_confidence": round(float(c.mean()), 4),
            "median_stop": float(np.median(stops)) if stops else None,
        }
        print(f"  tol={tol}: n={c.size}  all three {100*(c==1.0).mean():.1f}%  "
              f"at least two {100*(c>=2/3).mean():.1f}%  "
              f"median stop {np.median(stops) if stops else 'na'}")

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         text=True).strip()
    except Exception:
        commit = "not a git repo"
    rec = {
        "experiment": "segmenter_stability",
        "commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": args.manifest,
        "chemistry": args.chemistry,
        "seed": args.seed,
        "n_sampled": int(rows.size),
        "probe_samples": args.probe,
        "by_tolerance": out,
        "note": ("Self-consistency across three parameter variants of our own "
                 "segmenter, not accuracy against a known boundary. Replaces an "
                 "unsourced claim of 44% within 100 samples that this "
                 "measurement contradicts."),
    }
    Path(args.out).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
