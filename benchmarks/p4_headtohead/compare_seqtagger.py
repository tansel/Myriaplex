#!/usr/bin/env python3
"""Phase 4: our retrieval against SeqTagger, measured on the identical reads.

Nothing here is quoted from a paper: SeqTagger runs on our reads, its
predictions are joined to the same ground truth, and both tools are scored the
same way.

One asymmetry is unavoidable and is reported rather than hidden. SeqTagger's
b96_RNA002 chooses among 96 barcodes while our index holds only the barcodes
present in the evaluated run. Both framings are given: SeqTagger scored as
deployed, free to answer with any of its 96, and SeqTagger restricted to the
same vocabulary as our index, which is the like-for-like number.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.evaluate import (classification_metrics,  # noqa: E402
                                coverage_accuracy_curve, summarise)
from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import Manifest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def read_demux(path: str) -> dict[str, tuple[str, float]]:
    """Parse SeqTagger's demux table into read id -> (barcode, score).

    Columns are detected rather than assumed, because the layout has changed
    between releases and silently reading the wrong column would produce a
    plausible and completely wrong comparison.
    """
    op = gzip.open if path.endswith(".gz") else open
    out, header, cols = {}, None, {}
    with op(path, "rt") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if header is None:
                header = [c.strip().lower() for c in p]
                for i, c in enumerate(header):
                    if c in ("read_id", "readid", "read"):
                        cols["id"] = i
                    elif "barcode" in c and "p_" not in c:
                        cols["bc"] = i
                    elif c in ("qual", "quality", "baseq", "score", "confidence"):
                        cols["score"] = i
                if "id" not in cols or "bc" not in cols:
                    # No usable header, so treat the first line as data in the
                    # documented order.
                    cols = {"id": 0, "bc": 1}
                    header = []
                else:
                    continue
            if len(p) <= max(cols.values()):
                continue
            score = 0.0
            if "score" in cols:
                try:
                    score = float(p[cols["score"]])
                except ValueError:
                    score = 0.0
            out[p[cols["id"]].strip()] = (p[cols["bc"]].strip(), score)
    return out


def normalise_bc(name: str, rng_prefix: str) -> str:
    """Map SeqTagger's barcode naming onto ours.

    SeqTagger says bc_11 or barcode11 or SCBC-11; our manifests say
    1to24_bc11. Only the number is stable, so that is what is matched on.
    """
    if not name or name.lower() in ("unclassified", "na", "none", "-"):
        return ""
    m = re.search(r"(\d+)", name)
    return f"{rng_prefix}_bc{int(m.group(1))}" if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demux", required=True, help="SeqTagger *.demux.tsv.gz")
    ap.add_argument("--truth", required=True, help="the binned.tsv for this run")
    ap.add_argument("--range-prefix", default="1to24")
    ap.add_argument("--embeddings", required=True, help="our saved embeddings")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--reference-split", default="val")
    ap.add_argument("--query-split", default="test")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    truth = {}
    with open(args.truth) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[2].strip():
                truth[p[0].strip()] = f"{args.range_prefix}_bc{int(p[2])}"
    print(f"ground truth: {len(truth)} reads")

    man = Manifest.load(args.manifest)
    z = np.load(args.embeddings, allow_pickle=True)
    q_rows = z[f"{args.query_split}_rows"]
    q_ids = [r.decode() if isinstance(r, bytes) else str(r)
             for r in z[f"{args.query_split}_read_ids"]]
    q_true = np.array([man.barcodes[c] for c in z[f"{args.query_split}_labels"]],
                      dtype=object)
    q_emb = z[f"{args.query_split}_embeddings"]

    # Our index, built exactly as Phase 3 built it.
    r_emb = z[f"{args.reference_split}_embeddings"]
    r_lab = z[f"{args.reference_split}_labels"]
    idx = ReferenceIndex.build(r_emb, r_lab, names=man.barcodes)
    ours_pred, ours_score, ours_keep = idx.assign(q_emb, threshold=-1.0)
    vocab = set(idx.names)

    st = read_demux(args.demux)
    print(f"SeqTagger predictions: {len(st)} reads")

    # The comparison set: reads our tool scored, that SeqTagger also saw, and
    # that have ground truth. Anything else would compare different reads.
    keep = np.array([(rid in st) and (rid in truth) for rid in q_ids])
    n_shared = int(keep.sum())
    print(f"reads scored by both tools with ground truth: {n_shared}")
    if n_shared == 0:
        sys.exit("no overlap between the two tools' read sets")

    shared_ids = [rid for rid, k in zip(q_ids, keep) if k]
    gt = np.array([truth[r] for r in shared_ids], dtype=object)

    st_raw = np.array([normalise_bc(st[r][0], args.range_prefix)
                       for r in shared_ids], dtype=object)
    st_scores = np.array([st[r][1] for r in shared_ids], dtype=float)
    st_assigned = st_raw != ""

    # Restricted framing: a prediction outside our index counts as an
    # abstention rather than an error, which is the fairer like-for-like.
    st_restricted = np.array([p if p in vocab else "" for p in st_raw], dtype=object)

    rec = {
        "phase": 4,
        "experiment": "p4_head_to_head_seqtagger",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_reads_compared": n_shared,
        "our_vocabulary_size": len(idx),
        "note": ("Identical reads, identical ground truth, both tools scored "
                 "the same way. No number here is taken from a publication."),
        "seqtagger_as_deployed": classification_metrics(st_raw, gt, st_assigned),
        "seqtagger_restricted_to_our_vocabulary":
            classification_metrics(st_restricted, gt, st_restricted != ""),
    }

    ours_p = ours_pred[keep]
    ours_s = ours_score[keep]
    curve = coverage_accuracy_curve(ours_s, ours_p, gt)
    rec["ours"] = summarise(ours_p, gt, ours_s, np.ones(n_shared, dtype=bool), curve)
    rec["ours"]["curve"] = curve

    print("\n--- on the same reads ---")
    for k in ("seqtagger_as_deployed", "seqtagger_restricted_to_our_vocabulary"):
        m = rec[k]
        print(f"{k}:\n  precision {m['precision']:.4f}  recall {m['recall']:.4f}  "
              f"unclassified {m['unclassified_rate']:.4f}")
    m = rec["ours"]["at_full_coverage"]
    print(f"ours at full coverage:\n  precision {m['precision']:.4f}  "
          f"recall {m['recall']:.4f}  unclassified {m['unclassified_rate']:.4f}")
    for cov in ("at_coverage_95", "at_coverage_90", "at_coverage_75"):
        p = rec["ours"].get(cov)
        if p:
            print(f"  ours at coverage {p['coverage']:.2f}: accuracy {p['accuracy']:.4f}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = os.path.join(ROOT, "results",
                       f"p4_headtohead_{stamp}{'_' + args.tag if args.tag else ''}.json")
    with open(dst, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
