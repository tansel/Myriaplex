#!/usr/bin/env python3
"""Does the prediction follow the barcode or the signal after it?

Tansel's design, and it is the causal version of a question a window ablation
can only answer indirectly. Training on a post-barcode window shows that the
tail is *sufficient* to separate classes. It does not show that a model given
both actually uses it. This does: keep one read's barcode, replace what follows
with another read's tail, and see which way the prediction goes.

Three conditions on the same reads, using the dataset's own segment
coordinates:

  intact  the read as it is. Establishes the baseline the other two move from.
  sham    barcode from read X, tail taken from a different read carrying the
          same barcode. Nothing informative changes, so any drop here is the
          cost of splicing itself rather than of the swap. Without this the
          swap result cannot be read.
  swap    barcode from read X, tail from a read carrying a different barcode.
          If the prediction stays with X's barcode, the barcode is what the
          encoder uses. If it follows the donor, the tail is.

The splice happens in raw sample coordinates, before windowing, so the encoder
sees a continuous read of ordinary length rather than anything obviously
tampered with.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import Manifest, SignalReader  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_segments(path):
    seg = {}
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 3:
                try:
                    seg[p[0]] = (int(p[1]), int(p[2]))
                except ValueError:
                    pass
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--embeddings", required=True,
                    help="used to build the reference index")
    ap.add_argument("--segments", required=True)
    ap.add_argument("--run", default="GNXM374544",
                    help="the run the segment table covers")
    ap.add_argument("--per-barcode", type=int, default=250)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--margin", type=int, default=0,
                    help="samples to discard either side of the segment "
                         "boundary before splicing. The segmenter is a "
                         "threshold heuristic and its stop is approximate: too "
                         "early leaves barcode in the swapped tail and "
                         "overstates leakage, too late leaves transcript in the "
                         "kept part and understates it. A positive margin cuts "
                         "from the donor tail, a negative one from the kept "
                         "barcode, so running both directions bounds the error.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "splice_barcode_vs_tail.json"))
    args = ap.parse_args()

    import torch
    from myriaplex.model import (build_encoder, config_from_checkpoint,
                                 encoder_state_from_checkpoint)

    rng = np.random.default_rng(args.seed)
    seg = load_segments(args.segments)
    print(f"  {len(seg):,} segmented reads in {os.path.basename(args.segments)}")

    man = Manifest.load(args.manifest)
    names = list(man.barcodes)
    runs = list(man.runs)
    want_run = runs.index(args.run) if args.run in runs else None
    if want_run is None:
        sys.exit(f"run {args.run} not in the manifest; it holds {runs}")

    reader = SignalReader(man)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = config_from_checkpoint(ck)
    enc = build_encoder(cfg)
    enc.load_state_dict(encoder_state_from_checkpoint(ck))
    enc.eval().to(args.device)

    z = np.load(args.embeddings, allow_pickle=True)
    idx = ReferenceIndex.build(z["val_embeddings"], z["val_labels"], names=names)
    print(f"  index holds {len(idx)} barcodes")

    # Collect reads that are in the segmented run and long enough to splice.
    need = args.skip + args.window
    by_bc = defaultdict(list)
    for i in range(len(man)):
        if int(man.run_code[i]) != want_run:
            continue
        c = int(man.barcode_code[i])
        if c < 0 or len(by_bc[c]) >= args.per_barcode:
            continue
        rid = man.read_id[i]
        rid = rid.decode() if isinstance(rid, bytes) else str(rid)
        s = seg.get(rid)
        if not s:
            continue
        # The barcode must end inside the window, otherwise there is no tail
        # within what the encoder sees and the swap changes nothing.
        if not (args.skip < s[1] < need - 512):
            continue
        by_bc[c].append((i, s))
    codes = sorted(k for k, v in by_bc.items() if len(v) >= 8)
    total = sum(len(by_bc[c]) for c in codes)
    print(f"  {total:,} usable reads across {len(codes)} barcodes")
    if len(codes) < 2:
        sys.exit("need at least two barcodes with usable reads")

    def embed(sigs):
        out = []
        for k in range(0, len(sigs), 128):
            batch = sigs[k:k + 128]
            x = np.zeros((len(batch), args.window), dtype=np.float32)
            m = np.zeros((len(batch), args.window), dtype=bool)
            for j, s in enumerate(batch):
                w = s[args.skip:args.skip + args.window]
                x[j, :len(w)] = w
                m[j, :len(w)] = True
            med = np.median(x, axis=1, keepdims=True)
            mad = np.median(np.abs(x - med), axis=1, keepdims=True) * 1.4826
            x = (x - med) / np.maximum(mad, 1e-6)
            with torch.no_grad():
                e = enc(torch.from_numpy(x).to(args.device),
                        torch.from_numpy(m).to(args.device))
            out.append(e.cpu().numpy())
        return np.concatenate(out)

    conditions = {"intact": [], "sham": [], "swap": []}
    truth, donors = [], []
    for c in codes:
        others = [d for d in codes if d != c]
        for (i, (s0, s1)) in by_bc[c]:
            raw = reader.read(i, need + 4096)
            if raw is None or len(raw) < need:
                continue
            # sham: tail from another read of the same barcode
            pool_same = [x for x in by_bc[c] if x[0] != i]
            # swap: tail from a read of a different barcode
            d = int(rng.choice(others))
            pool_diff = by_bc[d]
            if not pool_same or not pool_diff:
                continue
            js, ss = pool_same[int(rng.integers(len(pool_same)))]
            jd, sd = pool_diff[int(rng.integers(len(pool_diff)))]
            tail_same = reader.read(js, need + 4096)
            tail_diff = reader.read(jd, need + 4096)
            if tail_same is None or tail_diff is None:
                continue
            if len(tail_same) < need or len(tail_diff) < need:
                continue
            keep = raw[:max(1, s1 - max(0, -args.margin))]
            def splice(donor, dseg):
                t = donor[dseg[1] + max(0, args.margin):]
                out = np.concatenate([keep, t])
                if len(out) < need:
                    out = np.concatenate([out, np.zeros(need - len(out), np.float32)])
                return out[:need + 2048]
            conditions["intact"].append(raw)
            conditions["sham"].append(splice(tail_same, ss))
            conditions["swap"].append(splice(tail_diff, sd))
            truth.append(c)
            donors.append(d)

    truth = np.array(truth)
    donors = np.array(donors)
    print(f"  spliced {len(truth):,} reads")
    if len(truth) < 50:
        sys.exit("too few spliced reads to conclude anything")

    rec = {"experiment": "splice_barcode_vs_tail",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "n_reads": int(len(truth)), "run": args.run,
           "window": args.window, "skip": args.skip, "margin": args.margin,
           "segmenter": ("dRNA_segmenter.py, a threshold heuristic: contiguous "
                         "region below mean minus half a standard deviation, "
                         "gaps under 1500 merged, first segment of 2000 to "
                         "200000 samples taken. Its start is 999 for 91% of "
                         "reads and carries no information; only stop is a "
                         "measurement."),
           "conditions": {}}

    name_arr = np.array(idx.names, dtype=object)
    truth_names = np.array([names[c] for c in truth], dtype=object)
    donor_names = np.array([names[c] for c in donors], dtype=object)

    print(f"\n{'condition':<9}{'follows barcode':>18}{'follows donor':>16}")
    for cond in ("intact", "sham", "swap"):
        emb = embed(conditions[cond])
        _, order = idx.search(emb, top_k=1)
        pred = name_arr[order[:, 0]]
        f_bc = float((pred == truth_names).mean())
        f_dn = float((pred == donor_names).mean()) if cond == "swap" else float("nan")
        print(f"{cond:<9}{f_bc:>18.4f}" +
              (f"{f_dn:>16.4f}" if cond == "swap" else f"{'n/a':>16}"))
        rec["conditions"][cond] = {"follows_barcode": round(f_bc, 5),
                                   "follows_donor": None if cond != "swap" else round(f_dn, 5)}

    i_, s_, w_ = (rec["conditions"][k]["follows_barcode"] for k in ("intact", "sham", "swap"))
    print()
    if s_ < i_ - 0.15:
        print("  The sham splice alone cost accuracy, so the join is an artefact")
        print("  the encoder reacts to and the swap cannot be read cleanly.")
        rec["verdict"] = "splice_artefact_dominates"
    elif w_ >= s_ - 0.10:
        print("  Replacing the tail with one from a different barcode barely")
        print("  moved the prediction. The encoder is reading the barcode.")
        rec["verdict"] = "barcode_drives_prediction"
    elif rec["conditions"]["swap"]["follows_donor"] > w_:
        print("  The prediction followed the donor more often than the barcode.")
        print("  The encoder is substantially reading what comes after the")
        print("  barcode, and accuracy figures measure more than demultiplexing.")
        rec["verdict"] = "tail_drives_prediction"
    else:
        print("  Mixed: the swap degraded the prediction without transferring it")
        print("  to the donor, so both regions contribute.")
        rec["verdict"] = "both_contribute"

    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
