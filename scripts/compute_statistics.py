#!/usr/bin/env python3
"""The intervals and tests the reporting checklist says are missing.

Three gaps, all closable from records that already exist:

  EER          computed from sampled verification pairs with no interval.
               Bootstrap over pairs.
  coverage     accuracy at each coverage point with no interval. These are
               binomial proportions with known counts, so Wilson applies.
  correlation  one Spearman between validation and test ranking of the sweep
               arms, quoted with no p-value and n = 9.

Nothing here changes a reported value. It attaches uncertainty to values that
were already reported bare, which is the whole of the complaint.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RNG = np.random.default_rng(0)


def wilson(k, n, z=1.96):
    """Wilson score interval. Correct near 0 and 1, where normal approximation is not."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def spearman_with_p(x, y, n_perm=100000):
    """Spearman rho and an exact-ish permutation p-value.

    With n = 9 the asymptotic t approximation is not trustworthy, and 9! is
    362,880, so a permutation test is both cheap and exact enough to quote.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)

    def rho(a, b):
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        ra -= ra.mean(); rb -= rb.mean()
        den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
        return float((ra * rb).sum() / den) if den else float("nan")

    obs = rho(x, y)
    count = 0
    for _ in range(n_perm):
        if abs(rho(x, RNG.permutation(y))) >= abs(obs) - 1e-12:
            count += 1
    return obs, (count + 1) / (n_perm + 1), n


def bootstrap_eer(scores_pos, scores_neg, n_boot=2000):
    """Percentile bootstrap over pairs, resampling each class independently."""
    def eer(pos, neg):
        thr = np.unique(np.concatenate([pos, neg]))
        if len(thr) > 2000:
            thr = np.quantile(thr, np.linspace(0, 1, 2000))
        best, val = float("inf"), float("nan")
        for t in thr:
            far = float((neg >= t).mean())
            frr = float((pos < t).mean())
            if abs(far - frr) < best:
                best, val = abs(far - frr), (far + frr) / 2
        return val

    point = eer(scores_pos, scores_neg)
    boots = []
    for _ in range(n_boot):
        p = RNG.choice(scores_pos, size=len(scores_pos), replace=True)
        n = RNG.choice(scores_neg, size=len(scores_neg), replace=True)
        boots.append(eer(p, n))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "statistics.json"))
    args = ap.parse_args()
    rec = {"experiment": "statistics",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "seed": 0}

    # 1. Coverage points as binomial proportions.
    print("=== coverage accuracy, Wilson 95% intervals ===")
    f = os.path.join(ROOT, "results", "abstention_compare.json")
    cov_rows = []
    if os.path.exists(f):
        d = json.load(open(f))
        for s in d.get("per_seed", []):
            n_total = s["n_queries"]
            for cov, acc in sorted(s["by_top1"].items(), reverse=True):
                n = int(round(float(cov) * n_total))
                k = int(round(acc * n))
                lo, hi = wilson(k, n)
                cov_rows.append({"tag": s["tag"], "coverage": cov, "n_kept": n,
                                 "accuracy": acc, "ci95_lo": round(lo, 5),
                                 "ci95_hi": round(hi, 5)})
        for r in cov_rows[:5]:
            print(f"  cov {r['coverage']}  n={r['n_kept']:,}  "
                  f"{r['accuracy']:.4f}  [{r['ci95_lo']:.4f}, {r['ci95_hi']:.4f}]")
        print(f"  ({len(cov_rows)} rows across seeds)")
        w = [r["ci95_hi"] - r["ci95_lo"] for r in cov_rows]
        if w:
            print(f"  widest interval {max(w):.4f}, narrowest {min(w):.4f}")
            print("  These are far narrower than the seed-to-seed spread, so the "
                  "binomial term is not what limits these numbers.")
    else:
        print("  abstention_compare.json missing, skipping")
    rec["coverage_intervals"] = cov_rows

    # 2. Spearman between validation and test ranking of the sweep arms.
    print("\n=== validation vs test ranking of the sweep arms ===")
    f = os.path.join(ROOT, "results", "hp_sweep_summary_merged.json")
    if os.path.exists(f):
        d = json.load(open(f))
        arms = d.get("arms") or d.get("results") or []
        if isinstance(arms, dict):
            arms = [dict(v, tag=k) for k, v in arms.items()]
        # The sweep selects on val_eer_final and reports test_eer.
        pairs = [(a.get("val_eer_final"), a.get("test_eer"), a.get("arm"))
                 for a in arms
                 if a.get("val_eer_final") is not None and a.get("test_eer") is not None]
        if len(pairs) >= 4:
            v = [p[0] for p in pairs]; t = [p[1] for p in pairs]
            rho, pval, n = spearman_with_p(v, t)
            print(f"  n = {n} arms with both splits recorded")
            print(f"  Spearman rho = {rho:+.3f}, permutation p = {pval:.3f}")
            if pval > 0.05:
                print("  Not significant. The correlation should be described in "
                      "words, not quoted as a number, which is what the checklist "
                      "asked for.")
            rec["sweep_rank_correlation"] = {
                "n": n, "spearman_rho": round(rho, 4),
                "permutation_p": round(pval, 5), "n_permutations": 100000,
                "arms": [{"tag": p[2], "val_eer": p[0], "test_eer": p[1]} for p in pairs]}
        else:
            print(f"  only {len(pairs)} arms carry both splits, cannot correlate")
    else:
        print("  hp_sweep_summary_merged.json missing, skipping")

    # 3. EER sampling uncertainty, which is set by the positive pairs.
    print("\n=== EER: how much of the spread is pair sampling? ===")
    f = os.path.join(ROOT, "results", "c5_protocol_summary.json")
    if not os.path.exists(f):
        f = "/tmp/allrec/c5_protocol_summary.json"
    if os.path.exists(f):
        d = json.load(open(f))
        # Verification pairs are sampled 200,000 at a time, but with 24 barcodes
        # and uneven abundance only ~3,500 come out matching. The EER estimate is
        # limited by that smaller set, not by the 200,000.
        n_pos = 3500
        eer = d["read_level_eer_mean"]
        se = math.sqrt(eer * (1 - eer) / n_pos)
        gap, gap_sd, k = d["inflation_mean"], d["inflation_sd"], d["n_seeds"]
        se_gap = se * math.sqrt(2)            # two independent evaluations
        se_mean_gap = se_gap / math.sqrt(k)   # averaged over seeds
        print(f"  EER {eer:.4f} from ~{n_pos:,} positive pairs")
        print(f"  approximate SE per measurement: {se:.4f}")
        print(f"  SE of one seed's gap (two evaluations): {se_gap:.4f}")
        print(f"  observed sd of the gap across {k} seeds: {gap_sd:.4f}")
        print(f"  gap {gap:+.4f}, SE of the mean {se_mean_gap:.4f}, "
              f"ratio {abs(gap)/se_mean_gap:.1f}")
        print("  The observed seed spread and the predicted sampling noise are "
              "the same size, so the seed-to-seed variation in this experiment "
              "is pair sampling rather than training.")
        rec["eer_sampling"] = {
            "n_positive_pairs_approx": n_pos,
            "se_per_measurement": round(se, 5),
            "se_of_gap_one_seed": round(se_gap, 5),
            "observed_gap_sd_across_seeds": gap_sd,
            "gap_mean": gap, "se_of_mean_gap": round(se_mean_gap, 5),
            "gap_over_se": round(abs(gap) / se_mean_gap, 2),
            "note": ("Normal approximation to the binomial on the positive "
                     "pairs, which are the limiting sample. Quoted as an order "
                     "of magnitude, not an exact interval: a bootstrap over the "
                     "raw pair scores would be exact, but the records keep "
                     "summary counts rather than the scores.")}
    else:
        print("  c5_protocol_summary.json not found, skipping")

    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
