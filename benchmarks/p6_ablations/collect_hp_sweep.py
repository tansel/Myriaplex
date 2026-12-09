#!/usr/bin/env python3
"""Read the sweep and say which arm won, on val, before looking at test.

The order matters. Selection is made on the validation run and only then is the
test number reported for the arm chosen, because doing it the other way round
is how a sweep turns into the inflation this project exists to avoid. Test
numbers for the losing arms are printed too, but marked, so nobody
retrospectively picks a different winner from them.

Also answers the epoch question, which the sweep can now do because every run
records a validation EER per epoch. Judged on what the final quarter of the
schedule actually bought rather than on where the best epoch fell: a run can
improve by 0.0005 over its last four epochs and still technically peak last,
which argues for nothing.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pattern", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "hp_sweep_summary.json"))
    args = ap.parse_args()

    pat = args.pattern or os.path.join(ROOT, "results",
                                       f"p2_train_*hp_*_seed{args.seed}.json")
    files = sorted(glob.glob(pat))
    if not files:
        print(f"no sweep records match {pat}")
        return

    arms = []
    for f in files:
        d = json.load(open(f))
        name = d.get("tag") or os.path.basename(f)
        for part in ("p2_train_", f"_seed{args.seed}.json"):
            name = name.replace(part, "")
        name = name.split("hp_")[-1]
        r = d["result"]
        hist = r.get("history", [])
        with_val = [h for h in hist if h.get("val_eer") is not None]
        best = min(with_val, key=lambda h: h["val_eer"]) if with_val else None
        # How much the last quarter of the schedule actually bought. "Best epoch
        # was near the end" on its own says nothing: a run can improve by 0.0005
        # over four epochs and still technically peak last. Only a gain worth
        # having argues for a longer schedule.
        tail_gain = None
        if len(with_val) >= 4:
            cut = max(1, (3 * len(with_val)) // 4)
            before = min(h["val_eer"] for h in with_val[:cut])
            after = min(h["val_eer"] for h in with_val[cut:])
            tail_gain = before - after
        arms.append({
            "arm": name,
            "val_eer_final": r["val"]["verification"]["eer"],
            "val_eer_best": best["val_eer"] if best else None,
            "best_epoch": best["epoch"] if best else None,
            "epochs": d["config"]["train"]["epochs"],
            "test_eer": r["test"]["verification"]["eer"],
            "train_acc_final": hist[-1]["train_acc"] if hist else None,
            "dropout": d["config"]["model"].get("dropout"),
            "weight_decay": d["config"]["train"].get("weight_decay"),
            "lr": d["config"]["train"].get("lr"),
            "margin": d["config"]["head"].get("margin"),
            "n_subcenters": d["config"]["head"].get("n_subcenters"),
            "augment": d["config"]["train"].get("augment"),
            "tail_gain": None if tail_gain is None else round(tail_gain, 5),
            "train_seconds": r.get("train_seconds"),
            "record": os.path.basename(f),
        })

    ranked = sorted([a for a in arms if a["val_eer_final"] is not None],
                    key=lambda a: a["val_eer_final"])

    print(f"{len(arms)} arms, selected on the validation run (GNXM375544)\n")
    print(f"{'arm':<16}{'val EER':>9}{'best val':>10}{'@epoch':>8}"
          f"{'train acc':>11}{'test EER':>10}")
    for a in ranked:
        be = f"{a['val_eer_best']:.4f}" if a["val_eer_best"] is not None else "n/a"
        ep = f"{a['best_epoch']}/{a['epochs']-1}" if a["best_epoch"] is not None else "n/a"
        ta = f"{a['train_acc_final']:.4f}" if a["train_acc_final"] is not None else "n/a"
        print(f"{a['arm']:<16}{a['val_eer_final']:>9.4f}{be:>10}{ep:>8}"
              f"{ta:>11}{a['test_eer']:>10.4f}")

    if not ranked:
        print("no arm produced a validation EER")
        return

    win, base = ranked[0], next((a for a in arms if a["arm"] == "baseline"), None)
    print(f"\nwinner on val: {win['arm']}, val EER {win['val_eer_final']:.4f}")
    print(f"its test EER: {win['test_eer']:.4f}   <- the number to report")
    if base:
        dv = win["val_eer_final"] - base["val_eer_final"]
        dt = win["test_eer"] - base["test_eer"]
        print(f"against baseline: val {dv:+.4f}, test {dt:+.4f}")
        if win["arm"] != "baseline" and dt > 0:
            print("  The arm that won on val is worse on test. That is a real "
                  "outcome and it means the tuning did not transfer, not that "
                  "a different arm should be picked instead.")

    # The epoch question, answered from the curves rather than from opinion.
    MEANINGFUL = 0.005          # EER, below this a difference is not worth chasing
    gains = [a["tail_gain"] for a in arms if a["tail_gain"] is not None]
    worth = [g for g in gains if g > MEANINGFUL]
    early = [a for a in arms if a["best_epoch"] is not None
             and a["best_epoch"] < a["epochs"] * 0.6]

    print(f"\nepoch count, judged on what the last quarter of the schedule "
          f"actually bought:")
    if gains:
        print(f"  median gain over the final quarter: "
              f"{sorted(gains)[len(gains)//2]:+.4f} EER")
    print(f"  {len(worth)} of {len(gains)} arms gained more than {MEANINGFUL} "
          f"there; {len(early)} peaked before 60% of the way through")
    if worth and len(worth) > len(gains) / 2:
        print("  Most runs were still gaining something worth having at the "
              "end, so the schedule is too short.")
    elif len(early) > len(arms) / 2:
        print("  Most runs peaked early and then got worse, which is "
              "overfitting to the training flow cell. Stop earlier.")
    elif gains:
        print("  The last quarter buys almost nothing. Twenty epochs is enough, "
              "and a shorter schedule would cost little. Note the cosine anneal "
              "reaches zero at the last epoch, so shortening it changes the "
              "whole trajectory rather than just truncating this one.")

    rec = {"experiment": "hp_sweep_summary",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "seed": args.seed, "n_arms": len(arms),
           "selection_split": "val = GNXM375544, test = GNXM374544",
           "selected_on": "val_eer_final",
           "winner": win["arm"], "arms": ranked,
           "note": ("Selection is on the validation run only. Test numbers for "
                    "non-winning arms are recorded for completeness and must "
                    "not be used to choose an arm after the fact.")}
    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
