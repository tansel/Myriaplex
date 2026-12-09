"""Top-1 retrieval agreement for the DNA barcode encoders.

train_encoder reports verification EER, which asks whether two reads carry the
same barcode. The number this paper reports is different: embed a read, compare
it against one reference row per barcode, take the best, and ask how often that
is the barcode Dorado assigned. The RNA results come from a separate indexing
step for the same reason, and this is its DNA counterpart.

Cross-run throughout. The index is built from the flow cells the encoder trained
on and scored on a flow cell used for neither training nor window selection, so
no read from the scored run contributes a reference row.
"""
from __future__ import annotations

import argparse, glob, json, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from myriaplex.io import Manifest, WindowDataset, make_loader        # noqa: E402
from myriaplex.model import (                                        # noqa: E402
    build_encoder, config_from_checkpoint, encoder_state_from_checkpoint)
from myriaplex.train import git_commit, hardware                     # noqa: E402


def embed(enc, man, rows, a, dev):
    dl = make_loader(WindowDataset(man, rows=rows, window=a.window, skip=a.skip),
                     batch_size=a.batch_size, num_workers=a.workers, shuffle=False)
    E, L = [], []
    enc.eval()
    with torch.no_grad():
        for b in dl:
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                e = enc(b["signal"].to(dev), b["mask"].to(dev))
            E.append(e.float().cpu()); L.append(b["barcode_label"])
    return torch.cat(E), torch.cat(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--index-runs", required=True, help="comma separated")
    ap.add_argument("--score-run", required=True)
    ap.add_argument("--per-class", type=int, default=500,
                    help="reference reads per barcode")
    ap.add_argument("--max-score", type=int, default=200000)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.checkpoint, map_location="cpu")
    enc = build_encoder(config_from_checkpoint(ck))
    enc.load_state_dict(encoder_state_from_checkpoint(ck), strict=True)
    enc = enc.to(dev)

    man = Manifest.load(a.manifest)
    runs = np.array([r.decode() if isinstance(r, bytes) else str(r) for r in man.runs])
    rc, bc = man.run_code[:], man.barcode_code[:]
    idx_codes = [int(np.where(runs == r)[0][0]) for r in a.index_runs.split(",")]
    sc_code = int(np.where(runs == a.score_run)[0][0])
    classes = sorted(int(c) for c in np.unique(bc[bc >= 0]))

    ref_rows = []
    for c in classes:
        pool = np.where(np.isin(rc, idx_codes) & (bc == c))[0]
        if pool.size == 0:
            continue
        if pool.size > a.per_class:
            pool = rng.choice(pool, a.per_class, replace=False)
        ref_rows.append(np.sort(pool))
    ref_rows = np.sort(np.concatenate(ref_rows))
    q_rows = np.where(rc == sc_code)[0]
    if q_rows.size > a.max_score:
        q_rows = np.sort(rng.choice(q_rows, a.max_score, replace=False))
    print(f"  index from {len(ref_rows):,} reads over {len(classes)} barcodes; "
          f"scoring {len(q_rows):,} reads of {a.score_run}")

    re_, rl = embed(enc, man, ref_rows, a, dev)
    present = [c for c in classes if (rl == c).any()]
    cent = torch.stack([F.normalize(re_[rl == c].mean(0), dim=0) for c in present])
    qe, ql = embed(enc, man, q_rows, a, dev)
    ids = [r.decode() if isinstance(r, bytes) else str(r) for r in man.read_id]
    q_ids = [ids[r] for r in q_rows]
    pred = torch.tensor(present)[(qe @ cent.T).argmax(1)]
    truth = ql
    ok = truth >= 0
    agree = float((pred[ok] == truth[ok]).float().mean())

    names = [b.decode() if isinstance(b, bytes) else str(b) for b in man.barcodes]
    per = {}
    for c in present:
        m = ok & (truth == c)
        if m.any():
            per[names[c]] = round(float((pred[m] == c).float().mean()), 5)
    worst = sorted(per.items(), key=lambda kv: kv[1])[:5]

    print(f"\n  top-1 agreement with Dorado: {agree:.5f}  (chance {1/len(present):.5f})")
    print(f"  worst five barcodes: {worst}")

    rec = {"experiment": "dna_retrieval_agreement",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "git_commit": git_commit(), "hardware": hardware(dev),
           "config": vars(a), "seed": a.seed,
           "checkpoint": a.checkpoint,
           "n_barcodes": len(present), "n_index_reads": int(len(ref_rows)),
           "n_scored": int(ok.sum().item()),
           "agreement": round(agree, 5),
           "chance": round(1 / len(present), 5),
           "per_barcode_agreement": per,
           "worst_five": worst,
           # Required so any later metric can be recomputed without the GPU.
           # Omitting these once already forced a rerun when an independent
           # label from plasmid alignment became available.
           "per_read": [{"read_id": rid, "pred": names[int(p_)], "dorado": names[int(t_)]}
                        for rid, p_, t_ in zip(q_ids, pred.tolist(), truth.tolist())],
           "note": ("Labels are Dorado's own barcode calls, so this is agreement "
                    "rather than accuracy. The index is built only from the flow "
                    "cells the encoder trained on; the scored flow cell "
                    "contributes no reference row.")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=2, default=str))
    print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
