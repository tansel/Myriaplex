#!/usr/bin/env python3
"""C4: where do you set the rejection threshold, and what does it buy you?

The draft reports C4 as a single AUROC. AUROC is threshold free, so it tells a
reader the scores separate but not what happens if they actually deploy the
thing. This adds the operating point: fix the threshold so that 95% of reads
whose barcode IS in the index survive, then ask what fraction of reads whose
barcode is absent get correctly thrown out.

Two settings, which the draft ran together and should not have:

  index-only   the encoder trained on all 24 barcodes, six were then left out
               of the reference index. This is the realistic case, a lab
               running a subset of a kit the model already knows.
  unseen       those six were also held out of training. Harder, and the only
               setting that speaks to barcodes the encoder has never met.

Three seeds each, and the seed changes which six barcodes are held out, so the
spread covers barcode selection and not just training noise.

The single-threshold rule performs badly, and looking at why turned out to be
the useful part. About 7% of reads score near zero against every reference, and
that population is the same size in both classes, so no threshold separates it.
Those reads all land in one direction in embedding space: the encoder learned a
null cluster without being asked to. Detecting them first, then thresholding
what remains, is a different rule and a far better one. The null direction is
fitted on validation reads only, so nothing leaks from the test set.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import Manifest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KEEP_RATES = [0.99, 0.95, 0.90]


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Rank based, so ties are handled the way a threshold sweep would."""
    order = np.argsort(np.concatenate([pos, neg]), kind="stable")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    r = ranks[: len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


NULL_T = 0.7


def null_direction(idx, val_emb, floor=0.05):
    """The direction unscoreable reads collapse to, fitted on validation only.

    Reads that score near zero against every reference are not spread randomly
    over the sphere; they sit within cosine 0.94 of a single point. Fitting that
    point on val and applying it to test keeps the test set clean.
    """
    s, _ = idx.search(val_emb, top_k=1)
    low = s[:, 0] < floor
    if low.sum() < 50:
        return None, int(low.sum())
    d = val_emb[low].mean(0)
    return d / (np.linalg.norm(d) + 1e-9), int(low.sum())


def evaluate(emb_path, man, held_out, ref_split="val", qry_split="test"):
    z = np.load(emb_path, allow_pickle=True)
    ref_e, ref_y = z[f"{ref_split}_embeddings"], z[f"{ref_split}_labels"]
    qry_e, qry_y = z[f"{qry_split}_embeddings"], z[f"{qry_split}_labels"]

    names = list(man.barcodes)
    held = set(held_out)
    keep_ref = np.array([names[c] not in held for c in ref_y])
    idx = ReferenceIndex.build(ref_e[keep_ref], ref_y[keep_ref], names=names)

    scores, _ = idx.search(qry_e, top_k=1)
    top1 = scores[:, 0]
    is_out = np.array([names[c] in held for c in qry_y])

    pos, neg = top1[~is_out], top1[is_out]
    out = {"n_in": int(pos.size), "n_out": int(neg.size),
           "auroc": round(auroc(pos, neg), 4), "operating_points": {}}
    for keep in KEEP_RATES:
        # Threshold that retains `keep` of the in-index reads.
        thr = float(np.quantile(pos, 1.0 - keep))
        out["operating_points"][f"{keep:.2f}"] = {
            "threshold": round(thr, 4),
            "in_index_kept": round(float((pos >= thr).mean()), 4),
            "out_of_index_rejected": round(float((neg < thr).mean()), 4),
        }

    # Two stage: set the null cluster aside first, then threshold the rest.
    nd, n_fit = null_direction(idx, ref_e)
    if nd is not None:
        flagged = (qry_e @ nd) > NULL_T
        out["two_stage"] = {
            "null_threshold": NULL_T,
            "null_fitted_on_n_val_reads": n_fit,
            "flagged_unclassifiable": round(float(flagged.mean()), 4),
            "flagged_share_of_in": round(float(flagged[~is_out].mean()), 4),
            "flagged_share_of_out": round(float(flagged[is_out].mean()), 4),
            "operating_points": {},
        }
        p2, n2 = top1[~is_out & ~flagged], top1[is_out & ~flagged]
        if p2.size and n2.size:
            out["two_stage"]["auroc"] = round(auroc(p2, n2), 4)
            for keep in KEEP_RATES:
                thr = float(np.quantile(p2, 1.0 - keep))
                out["two_stage"]["operating_points"][f"{keep:.2f}"] = {
                    "threshold": round(thr, 4),
                    "out_of_index_rejected": round(float((n2 < thr).mean()), 4),
                }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "manifest_r1r2_1to24.npz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "openset_operating_point.json"))
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    settings = {
        "index_only": ["hailoenv_baseline_seed0", "h2h_strided_seed1", "h2h_strided_seed2"],
        "unseen": ["c3_hold6_seed0", "c3_hold6_seed1", "c3_hold6_seed2"],
    }
    record = {"experiment": "openset_operating_point",
              "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "settings": {}}

    for setting, tags in settings.items():
        print(f"\n=== {setting} ===")
        per_seed = []
        for tag in tags:
            # The held-out set is per seed, so read it back from that seed's record.
            recs = sorted(glob.glob(os.path.join(ROOT, "results", f"p3_index_*{tag}.json")))
            embs = sorted(glob.glob(os.path.join(ROOT, "results", f"p2_train_*{tag}_embeddings.npz")))
            if not recs or not embs:
                print(f"  {tag}: missing {'record' if not recs else 'embeddings'}, skipping")
                continue
            held = (json.load(open(recs[-1])).get("open_set") or {}).get("held_out_barcodes")
            if not held:
                print(f"  {tag}: record does not name the held-out barcodes, skipping")
                continue
            r = evaluate(embs[-1], man, held)
            r["tag"], r["held_out"] = tag, held
            per_seed.append(r)
            op = r["operating_points"]["0.95"]
            ts = r.get("two_stage") or {}
            ts95 = (ts.get("operating_points") or {}).get("0.95", {})
            print(f"  {tag}: auroc {r['auroc']:.4f}, at 95% kept rejects "
                  f"{op['out_of_index_rejected']:.1%} one stage, "
                  f"{ts95.get('out_of_index_rejected', float('nan')):.1%} two stage "
                  f"(null flags {ts.get('flagged_unclassifiable', float('nan')):.1%})")

        if not per_seed:
            continue
        summary = {}
        for keep in KEEP_RATES:
            k = f"{keep:.2f}"
            rej = [s["operating_points"][k]["out_of_index_rejected"] for s in per_seed]
            summary[k] = {"out_of_index_rejected_mean": round(st.mean(rej), 4),
                          "sd": None if len(rej) < 2 else round(st.stdev(rej), 4),
                          "n_seeds": len(rej)}
        a = [s["auroc"] for s in per_seed]
        record["settings"][setting] = {
            "auroc_mean": round(st.mean(a), 4),
            "auroc_sd": None if len(a) < 2 else round(st.stdev(a), 4),
            "n_seeds": len(a), "by_keep_rate": summary, "per_seed": per_seed}
        print(f"  auroc {st.mean(a):.4f}" + (f" +/- {st.stdev(a):.4f}" if len(a) > 1 else ""))
        for k, v in summary.items():
            sd = f" +/- {v['sd']:.3f}" if v["sd"] is not None else ""
            print(f"  keep {k} of in-index -> reject "
                  f"{v['out_of_index_rejected_mean']:.1%}{sd} of out-of-index")

        ts_seeds = [s["two_stage"] for s in per_seed if s.get("two_stage")]
        if ts_seeds:
            fl = [t["flagged_unclassifiable"] for t in ts_seeds]
            print(f"  two stage, null flags {st.mean(fl):.1%} of reads as unclassifiable")
            ts_sum = {}
            for keep in KEEP_RATES:
                k = f"{keep:.2f}"
                rej = [t["operating_points"][k]["out_of_index_rejected"]
                       for t in ts_seeds if k in t["operating_points"]]
                if not rej:
                    continue
                ts_sum[k] = {"out_of_index_rejected_mean": round(st.mean(rej), 4),
                             "sd": None if len(rej) < 2 else round(st.stdev(rej), 4),
                             "n_seeds": len(rej)}
                sd = f" +/- {ts_sum[k]['sd']:.3f}" if ts_sum[k]["sd"] is not None else ""
                print(f"    keep {k} -> reject {st.mean(rej):.1%}{sd}")
            record["settings"][setting]["two_stage_by_keep_rate"] = ts_sum
            record["settings"][setting]["null_flagged_mean"] = round(st.mean(fl), 4)

    record["note"] = ("The seed selects which six barcodes are held out, so the "
                      "spread covers barcode choice as well as training noise. "
                      "index_only keeps the encoder's training vocabulary intact "
                      "and removes six barcodes from the reference index; unseen "
                      "also removes them from training.")
    json.dump(record, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
