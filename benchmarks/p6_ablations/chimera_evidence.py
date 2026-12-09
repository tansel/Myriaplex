#!/usr/bin/env python3
"""Independent evidence on whether near-tie reads are chimeras.

Basecalling these reads directly is not available: they are RNA002 and Dorado
ships no RNA002 model. But SeqTagger has already basecalled every one of them,
and its output carries two things we can use without running anything new.

  adapter_end   where SeqTagger thinks the adapter region ends. A read carrying
                two ligated barcodes has more adapter to get through, so its
                adapter region should be longer.
  its own call  an independent tool's answer on the same read. If near-tie
                reads are genuinely ambiguous molecules rather than our model
                being unsure, a completely different method should also fail on
                them at an elevated rate.

The second is the important one, because it cannot be circular: SeqTagger works
in sequence space after basecalling and shares no machinery with our cosine
scores. If our near-ties were merely our own confusion, SeqTagger would have no
reason to struggle on the same reads.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import Manifest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--demux", required=True, help="SeqTagger demux.tsv.gz")
    # Optional. This only ever restricted the analysis to reads carrying a
    # label; the labels themselves come from the manifest, same as everywhere
    # else in the paper. The binned.tsv for these runs no longer exists, so
    # without it the mask requires only that SeqTagger called the read.
    ap.add_argument("--truth", default=None, help="binned.tsv for this run, if available")
    ap.add_argument("--range-prefix", default="1to24")
    ap.add_argument("--tie-threshold", type=float, default=0.02)
    ap.add_argument("--confident-threshold", type=float, default=0.50)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "chimera_evidence.json"))
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    z = np.load(args.embeddings, allow_pickle=True)
    ref_e, ref_y = z["val_embeddings"], z["val_labels"]
    qry_e, qry_y = z["test_embeddings"], z["test_labels"]
    ids = [r.decode() if isinstance(r, bytes) else str(r) for r in z["test_read_ids"]]

    idx = ReferenceIndex.build(ref_e, ref_y, names=man.barcodes)
    scores, order = idx.search(qry_e, top_k=2)
    gap = scores[:, 0] - scores[:, 1]
    names = np.array(idx.names, dtype=object)
    ours = names[order[:, 0]]
    true = np.array([man.barcodes[c] for c in qry_y], dtype=object)

    truth = {}
    if args.truth:
        with open(args.truth) as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[2].strip():
                    truth[p[0].strip()] = f"{args.range_prefix}_bc{int(p[2])}"

    st_call, st_adapter = {}, {}
    with gzip.open(args.demux, "rt") as fh:
        hdr = next(fh).rstrip("\n").split("\t")
        ci = {c: i for i, c in enumerate(hdr)}
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) <= max(ci.values()):
                continue
            rid = p[ci["read_id"]]
            try:
                st_call[rid] = f"{args.range_prefix}_bc{int(p[ci['barcode']])}"
            except ValueError:
                st_call[rid] = ""
            try:
                st_adapter[rid] = int(p[ci["adapter_end"]])
            except ValueError:
                pass

    if truth:
        have = np.array([r in st_call and r in truth for r in ids])
    else:
        have = np.array([r in st_call for r in ids])
    print(f"test reads {len(ids)}, with SeqTagger call and truth: {have.sum()}")

    tie = have & (gap < args.tie_threshold)
    conf = have & (gap >= args.confident_threshold)
    print(f"  near-tie (gap < {args.tie_threshold}): {tie.sum()}")
    print(f"  confident (gap >= {args.confident_threshold}): {conf.sum()}")

    def acc(mask, pred):
        m = mask
        return float((pred[m] == true[m]).mean()) if m.sum() else float("nan")

    st_pred = np.array([st_call.get(r, "") for r in ids], dtype=object)

    ours_tie, ours_conf = acc(tie, ours), acc(conf, ours)
    st_tie, st_conf = acc(tie, st_pred), acc(conf, st_pred)

    print(f"\n{'':22} {'near-tie':>10} {'confident':>10}")
    print(f"  {'our accuracy':20} {ours_tie:>10.4f} {ours_conf:>10.4f}")
    print(f"  {'SeqTagger accuracy':20} {st_tie:>10.4f} {st_conf:>10.4f}")

    ad = np.array([st_adapter.get(r, -1) for r in ids], dtype=float)
    ok = ad > 0
    at, ac = ad[tie & ok], ad[conf & ok]
    print(f"\nadapter region length, from SeqTagger")
    print(f"  near-tie:  median {np.median(at):.0f}  mean {at.mean():.0f}  n={at.size}")
    print(f"  confident: median {np.median(ac):.0f}  mean {ac.mean():.0f}  n={ac.size}")
    print(f"  ratio of medians: {np.median(at) / max(np.median(ac), 1):.2f}x")

    # Do the two tools agree on near-ties? Two independent methods failing on
    # the same reads is what a genuinely ambiguous molecule looks like.
    both_wrong_tie = float(((ours[tie] != true[tie]) & (st_pred[tie] != true[tie])).mean())
    both_wrong_conf = float(((ours[conf] != true[conf]) & (st_pred[conf] != true[conf])).mean())
    print(f"\nboth tools wrong on the same read")
    print(f"  near-tie:  {100 * both_wrong_tie:.1f}%")
    print(f"  confident: {100 * both_wrong_conf:.1f}%")

    rec = {
        "experiment": "chimera_evidence",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tie_threshold": args.tie_threshold,
        "confident_threshold": args.confident_threshold,
        "n_near_tie": int(tie.sum()),
        "n_confident": int(conf.sum()),
        "our_accuracy_near_tie": round(ours_tie, 5),
        "our_accuracy_confident": round(ours_conf, 5),
        "seqtagger_accuracy_near_tie": round(st_tie, 5),
        "seqtagger_accuracy_confident": round(st_conf, 5),
        "adapter_end_median_near_tie": float(np.median(at)),
        "adapter_end_median_confident": float(np.median(ac)),
        "both_tools_wrong_near_tie": round(both_wrong_tie, 5),
        "both_tools_wrong_confident": round(both_wrong_conf, 5),
        "note": ("SeqTagger works in sequence space after basecalling and "
                 "shares no machinery with our cosine scores, so its failure "
                 "on the same reads is independent evidence rather than a "
                 "restatement of ours."),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
