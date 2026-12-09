"""Does max cosine against the index separate unseen barcodes at all?

`retrain_from_rejected.py` found that a threshold keeping 95% of in-index reads
flags only 2.5% of reads from barcodes the encoder never saw, which is below the
4.7% flag rate over all reads. Taken at face value the unseen reads score higher
against the index than the in-index reads do, and the whole rejected-pile idea
collapses at the first step.

The appendix reports open-set AUROC of 0.833 for the same unseen setting, so one
of the two is wrong. This prints the score distributions and the AUROC directly
so the disagreement can be settled rather than argued.
"""
from __future__ import annotations

import argparse, json, sys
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


def auroc(pos, neg):
    """Rank based, so ties are handled properly."""
    x = np.concatenate([pos, neg])
    r = np.empty(len(x), dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    np_, nn = len(pos), len(neg)
    return float((r[:np_].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--train-record", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--reference-run", required=True)
    ap.add_argument("--score-run", required=True)
    ap.add_argument("--ref-per-class", type=int, default=500)
    ap.add_argument("--max-reads", type=int, default=40000)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=3)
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
    names = [b.decode() if isinstance(b, bytes) else str(b) for b in man.barcodes]
    held = set(json.load(open(a.train_record))["result"]["holdout_barcodes"])
    new_codes = {i for i, n in enumerate(names) if n in held}
    runs = np.array([r.decode() if isinstance(r, bytes) else str(r) for r in man.runs])
    rc, bc = man.run_code[:], man.barcode_code[:]
    ref_c = int(np.where(runs == a.reference_run)[0][0])
    sco_c = int(np.where(runs == a.score_run)[0][0])
    old_codes = sorted(set(int(c) for c in np.unique(bc[bc >= 0])) - new_codes)

    ref_rows = []
    for c in old_codes:
        idx = np.where((rc == ref_c) & (bc == c))[0]
        if len(idx) > a.ref_per_class:
            idx = rng.choice(idx, a.ref_per_class, replace=False)
        ref_rows.append(idx)
    ref_rows = np.sort(np.concatenate(ref_rows))
    re_, rl = embed(enc, man, ref_rows, a, dev)
    cent = torch.stack([F.normalize(re_[rl == c].mean(0), dim=0) for c in old_codes])

    out = {}
    for tag, code in (("same_run_as_index", ref_c), ("different_run", sco_c)):
        rows = np.where(rc == code)[0]
        if len(rows) > a.max_reads:
            rows = np.sort(rng.choice(rows, a.max_reads, replace=False))
        qe, ql = embed(enc, man, rows, a, dev)
        sim = (qe @ cent.T).max(1).values.numpy()
        t = ql.numpy()
        unseen = np.isin(t, list(new_codes))
        known = (~unseen) & (t >= 0)
        # AUROC with "unseen should score LOWER" as the positive detection case
        au = auroc(-sim[unseen], -sim[known])
        thr = float(np.quantile(sim[known], 0.05))
        rec = float((sim[unseen] < thr).mean())
        q = lambda v, p: float(np.quantile(v, p))
        out[tag] = {
            "n_known": int(known.sum()), "n_unseen": int(unseen.sum()),
            "known_mean": round(float(sim[known].mean()), 5),
            "unseen_mean": round(float(sim[unseen].mean()), 5),
            "known_quartiles": [round(q(sim[known], p), 4) for p in (.25, .5, .75)],
            "unseen_quartiles": [round(q(sim[unseen], p), 4) for p in (.25, .5, .75)],
            "auroc_unseen_scores_lower": round(au, 5),
            "threshold_at_95_retention": round(thr, 5),
            "recall_on_unseen_at_that_threshold": round(rec, 5),
        }
        print(f"  {tag}: known mean {out[tag]['known_mean']:.4f}, "
              f"unseen mean {out[tag]['unseen_mean']:.4f}, "
              f"AUROC {au:.4f}, recall at 95% retention {rec:.4f}")

    Path(a.out).write_text(json.dumps({
        "experiment": "reject_diagnostic",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(), "hardware": hardware(dev),
        "config": vars(a), "new_barcodes": sorted(held),
        "n_index_barcodes": len(old_codes), "results": out,
        "note": ("AUROC is oriented so that above 0.5 means unseen reads score "
                 "lower against the index than known reads, which is what a "
                 "rejection rule needs. The appendix reports 0.833 for this "
                 "setting using a different rule."),
    }, indent=2, default=str))
    print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
