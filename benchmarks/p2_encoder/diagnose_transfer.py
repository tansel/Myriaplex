#!/usr/bin/env python3
"""Why did held-out verification fail: unseen barcodes, or a run change?

The replicate 1 runs cover disjoint barcode ranges, so a cross-run split moves
both things at once. Held-out reads are from a different run AND carry barcodes
never trained on, and a single EER cannot say which one broke it.

This measures the embedding on reads the model did train on, held out only at
the read level. Those are seen barcodes from seen runs, so:

  low EER here   the representation is fine and the failure is transfer,
                 either to new barcodes or across runs
  high EER here  something more basic is wrong, and the training accuracy is
                 coming from somewhere other than a usable embedding
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.io import Manifest  # noqa: E402
from myriaplex.model import build_encoder  # noqa: E402
from myriaplex.splits import make_split  # noqa: E402
from myriaplex.train import TrainConfig, embed_split, verification_eer  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "manifest_rep1.npz"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-reads", type=int, default=30000)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "p2_transfer_diagnosis.json"))
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    split = make_split(man, "cross_run", args.seed)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    enc = build_encoder(ck["model_cfg"]).to(device)
    enc.load_state_dict(ck["encoder"])
    enc.eval()

    cfg = TrainConfig(window=args.window, skip=args.skip,
                      batch_size=args.batch_size, num_workers=6,
                      device=str(device))

    rng = np.random.default_rng(args.seed)
    out = {"checkpoint": os.path.basename(args.checkpoint), "seed": args.seed,
           "window": args.window, "skip": args.skip, "arms": {}}

    # Arm 1: reads the model trained on. Seen barcodes, seen runs.
    rows = split.train
    if rows.size > args.n_reads:
        rows = np.sort(rng.choice(rows, args.n_reads, replace=False))
    got = embed_split(enc, man, rows, cfg, device)
    out["arms"]["train_seen_barcodes_seen_runs"] = {
        "n_reads": int(rows.size),
        "n_barcodes": int(len(set(got["labels"].tolist()))),
        **verification_eer(got["embeddings"], got["labels"], seed=args.seed),
    }
    print("seen barcodes, seen runs:",
          json.dumps(out["arms"]["train_seen_barcodes_seen_runs"], indent=2))

    # Arm 2: the held-out run, restricted to one run so a mixed-run test set
    # cannot flatter or punish the number.
    for name in ("val", "test"):
        rows = getattr(split, name)
        if rows.size == 0:
            continue
        runs = np.unique(man.run_code[rows])
        for rc in runs:
            sel = rows[man.run_code[rows] == rc]
            if sel.size > args.n_reads:
                sel = np.sort(rng.choice(sel, args.n_reads, replace=False))
            got = embed_split(enc, man, sel, cfg, device)
            key = f"{name}_run_{man.runs[rc]}_unseen_barcodes"
            out["arms"][key] = {
                "n_reads": int(sel.size),
                "n_barcodes": int(len(set(got["labels"].tolist()))),
                **verification_eer(got["embeddings"], got["labels"], seed=args.seed),
            }
            print(key + ":", json.dumps(out["arms"][key], indent=2))

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
