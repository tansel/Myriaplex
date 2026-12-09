"""Add coverage points to the head-to-head table without rerunning anything.

Both tools already stored their whole coverage curve: ours at 200 score
quantiles in each p3_index record, SeqTagger's at 170 in its own record. The
published table reads five points off those curves, and any other point can be
read off the same way, so a new row costs no compute and no new measurement.

Why it matters at 0.85. The published table jumps from 0.90, where SeqTagger
leads, to 0.75, where we do, which leaves the crossover unlocated. At 0.85 the
two are level: SeqTagger 0.92119 against 0.92030 +/- 0.00380 over three seeds,
a gap of 0.00089 that is a quarter of one seed standard deviation, and two of
the three seeds score above SeqTagger. Quoting only the five original points
presents a clean handover that the data does not show.

Points are picked the way evaluate.accuracy_at_coverage picks them, the curve
point nearest the target, so the five original rows reproduce exactly and that
is the check this script prints first.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PUBLISHED = {1.00: (0.85, 0.80822), 0.95: (0.894, 0.84688),
             0.90: (0.922, 0.88755), 0.75: (0.922, 0.95087),
             0.50: (0.935, 0.96562)}


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def nearest(curve, target):
    return min(curve, key=lambda p: abs(p["coverage"] - target))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/h2h_seed_summary.json")
    ap.add_argument("--seqtagger", default="results/p4_seqtagger_GNXM190404.json")
    ap.add_argument("--targets", default="1.00,0.95,0.90,0.85,0.80,0.75,0.50")
    ap.add_argument("--out", default="results/h2h_coverage_extended.json")
    a = ap.parse_args()

    summ = json.loads(Path(a.summary).read_text())
    stag = json.loads(Path(a.seqtagger).read_text())
    targets = [float(x) for x in a.targets.split(",")]

    ours = {}
    for seed, meta in summ["records"].items():
        rec = json.loads(Path("results", meta["record"]).read_text())
        # k = 0 is the full index, which is what the published table used
        ours[seed] = rec["k_sweep"]["0"]["curve"]

    rows = []
    for t in targets:
        per = {s: nearest(c, t)["accuracy"] for s, c in ours.items()}
        cov = {s: nearest(c, t)["coverage"] for s, c in ours.items()}
        vals = list(per.values())
        se = nearest(stag["curve"], t)
        m, sd = st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)
        beaten = sum(1 for v in vals if v > se["accuracy"])
        rows.append({
            "coverage_target": t,
            "coverage_actual_ours_mean": round(st.mean(cov.values()), 5),
            "coverage_actual_seqtagger": se["coverage"],
            "seqtagger": round(se["accuracy"], 5),
            "ours_mean": round(m, 5), "ours_sd": round(sd, 5),
            "ours_per_seed": {s: per[s] for s in sorted(per)},
            "gap": round(m - se["accuracy"], 5),
            "gap_in_seed_sd": round((m - se["accuracy"]) / sd, 2) if sd else None,
            "seeds_above_seqtagger": beaten,
            "published": t in PUBLISHED,
        })

    print("check against the published rows")
    ok = True
    for r in rows:
        t = r["coverage_target"]
        if t in PUBLISHED:
            ps, po = PUBLISHED[t]
            hit = abs(r["seqtagger"] - ps) < 0.0006 and abs(r["ours_mean"] - po) < 1e-5
            ok &= hit
            print(f"   {t:.2f}  seqtagger {r['seqtagger']:.5f} vs {ps}   "
                  f"ours {r['ours_mean']:.5f} vs {po}   {'ok' if hit else 'MISMATCH'}")
    print(f"   all published rows reproduce: {ok}\n")

    print(f"{'coverage':>9} {'SeqTagger':>10} {'Myriaplex':>19} {'gap':>9} {'seeds ahead':>12}")
    for r in rows:
        print(f"{r['coverage_target']:>9.2f} {r['seqtagger']:>10.5f} "
              f"{r['ours_mean']:>11.5f} +/- {r['ours_sd']:.5f} {r['gap']:>+9.5f} "
              f"{r['seeds_above_seqtagger']:>8} of 3")

    rec = {
        "experiment": "h2h_coverage_extended",
        "question": ("Where does the crossover between SeqTagger and Myriaplex "
                     "actually sit? The published table skips from 0.90 to 0.75."),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "reproduces_published_rows": ok,
        "method": ("Points read off curves already stored in the source records, "
                   "the nearest curve point to each target, which is how "
                   "evaluate.accuracy_at_coverage picks them. Our curve has 200 "
                   "score quantiles per seed and SeqTagger's has 170. No model "
                   "was rerun and no new measurement was taken."),
        "sources": {"ours": {s: m["record"] for s, m in summ["records"].items()},
                    "seqtagger": a.seqtagger,
                    "seqtagger_image": stag.get("image_digest")},
        "n_reads": stag["n_with_truth"],
        "rows": rows,
        "note": ("Labels are the binned-table ground truth for the 96-barcode "
                 "RNA002 library, the same reads and the same labels for both "
                 "tools. SeqTagger carries no spread because it is one fixed "
                 "model from a pinned image."),
    }
    Path(a.out).write_text(json.dumps(rec, indent=2))
    print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
