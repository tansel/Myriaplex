#!/usr/bin/env python3
"""What the Hailo dilation cap costs, measured on two matched training runs.

The deployed trunk dilates up to 32. Hailo publishes a compiled HEF for a
network dilating to at most 4, so a variant that stays under that cap reaches
the window by striding at every stage instead. Both were trained here with
everything else held fixed, so the difference between them is the cap and
nothing else.

Reports accuracy across the coverage curve, not only at full coverage, because
the abstention behaviour is the part of this method that leads and a cap that
preserved top-1 while flattening the coverage curve would be a bad trade
reported as a good one.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

ARMS = [("baseline", "dilation 32, strides (1,2,2)"),
        ("hailo4", "dilation 4, strides (2,2,2)")]
COVERAGES = ["at_full_coverage", "at_coverage_95", "at_coverage_90",
             "at_coverage_75", "at_coverage_50"]


def newest(pattern):
    hits = sorted(glob.glob(pattern))
    return hits[-1] if hits else None


def load_arm(name, seed):
    tag = f"hailoenv_{name}_seed{seed}"
    tr = newest(os.path.join(ROOT, "results", f"p2_train_*{tag}.json"))
    ix = newest(os.path.join(ROOT, "results", f"p3_index_*{tag}.json"))
    if not tr:
        return None
    t = json.load(open(tr))
    enc, res, mc = t["result"]["encoder"], t["result"], t["config"]["model"]
    arm = {
        "arm": name, "train_record": os.path.basename(tr),
        "max_dilation": mc["max_dilation"],
        "stage_strides": mc["stage_strides"],
        "parameters": enc["parameters"],
        "receptive_field": enc.get("receptive_field_samples"),
        "train_seconds": res.get("train_seconds"),
        "val_eer": res["val"]["verification"]["eer"],
        "test_eer": res["test"]["verification"]["eer"],
        "git_commit": t.get("git_commit", "")[:8],
    }
    if ix:
        d = json.load(open(ix))
        arm["index_record"] = os.path.basename(ix)
        # k=0 means every available read enrolled, the setting the head-to-head
        # reports. Fall back to the largest k present.
        ks = d.get("k_sweep", {})
        key = "0" if "0" in ks else (max(ks, key=lambda x: int(x)) if ks else None)
        if key is not None:
            arm["k"] = key
            sweep = ks[key]
            arm["coverage"] = {}
            for c in COVERAGES:
                blk = sweep.get(c)
                if not blk:
                    continue
                arm["coverage"][c] = blk.get("accuracy",
                                             blk.get("accuracy_on_assigned"))
    return arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results",
                                                  "hailo_envelope_cost.json"))
    args = ap.parse_args()

    arms = {}
    for name, desc in ARMS:
        a = load_arm(name, args.seed)
        if a is None:
            print(f"missing: no training record for {name}")
            continue
        a["description"] = desc
        arms[name] = a

    if len(arms) < 2:
        sys.exit("need both arms before there is anything to compare")

    b, h = arms["baseline"], arms["hailo4"]

    print(f"{'':<22} {'baseline':>16} {'hailo4':>16} {'change':>12}")
    print(f"{'':<22} {b['description']:>16} {h['description']:>16}")

    def line(label, key, fmt="{:.4f}", lower_is_better=False, scale=1.0):
        bv, hv = b.get(key), h.get(key)
        if bv is None or hv is None:
            return
        d = (hv - bv) * scale
        arrow = ""
        if isinstance(bv, (int, float)) and bv:
            better = (d < 0) if lower_is_better else (d > 0)
            arrow = "  better" if better else ("  worse" if d else "  same")
        print(f"{label:<22} {fmt.format(bv):>16} {fmt.format(hv):>16} "
              f"{d:>+12.4f}{arrow}")

    print()
    print(f"{'parameters':<22} {b['parameters']:>16,} {h['parameters']:>16,} "
          f"{h['parameters']-b['parameters']:>+12,}")
    print(f"{'receptive field':<22} {b['receptive_field']:>16,} "
          f"{h['receptive_field']:>16,}")
    line("train seconds", "train_seconds", "{:.0f}", lower_is_better=True)
    line("val EER", "val_eer", lower_is_better=True)
    line("test EER", "test_eer", lower_is_better=True)

    if "coverage" in b and "coverage" in h:
        print(f"\nretrieval accuracy, k={b.get('k')} (all enrolled)")
        print(f"{'coverage':<22} {'baseline':>16} {'hailo4':>16} {'change':>12}")
        for c in COVERAGES:
            bv, hv = b["coverage"].get(c), h["coverage"].get(c)
            if bv is None or hv is None:
                continue
            label = c.replace("at_coverage_", "").replace("at_full_coverage", "100")
            print(f"{label:<22} {bv:>16.4f} {hv:>16.4f} {hv-bv:>+12.4f}")
    else:
        print("\nno retrieval records yet, so only the training numbers above "
              "are comparable")

    rec = {"experiment": "hailo_envelope_cost",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "seed": args.seed, "arms": arms,
           "note": ("Both arms trained here with the same manifest, split, "
                    "seed, epochs, window and head. The only difference is "
                    "max_dilation and stage_strides. One seed, so a difference "
                    "smaller than the seed spread seen elsewhere in this "
                    "project is not a result.")}
    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")
    print("One seed. Treat a small difference as unresolved, not as a finding.")


if __name__ == "__main__":
    main()
