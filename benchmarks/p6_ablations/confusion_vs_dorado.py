"""Per-barcode confusion matrix against Dorado on the shared RNA004 read set.

The paper reports a single agreement figure, 0.9945. A reviewer asked for the
breakdown, and rightly: a scalar cannot distinguish a method that is uniformly
good from one that fails on a particular barcode, and it cannot show whether
disagreements are symmetric. Both matter when the labels come from another tool
rather than from ground truth.

Scored on the same 100,000 read ids as every other tool in the comparison, so
the matrix is directly comparable with the aggregate already reported.
"""
from __future__ import annotations
import argparse, csv, json, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest-full", required=True)
    ap.add_argument("--manifest-hiconf", required=True)
    ap.add_argument("--query-ids", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--max-ref", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from myriaplex.io import Manifest, WindowDataset, make_loader
    from myriaplex.model import build_encoder
    from myriaplex.train import git_commit, hardware

    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("model_cfg") or ck.get("config", {}).get("model") or {"embed_dim": 192}
    enc = build_encoder(cfg).to(device).eval()
    enc.load_state_dict(ck.get("encoder") or ck.get("model") or ck.get("state_dict"))

    hi = Manifest.load(args.manifest_hiconf)
    full = Manifest.load(args.manifest_full)
    runs = list(hi.runs)
    test_run = runs[-1]
    ti = list(full.runs).index(test_run)
    rng = np.random.default_rng(0)

    ref_rows = np.flatnonzero(hi.run_code != runs.index(test_run))
    if ref_rows.size > args.max_ref:
        ref_rows = np.sort(rng.choice(ref_rows, args.max_ref, replace=False))

    with open(args.query_ids, newline="", encoding="utf-8") as fh:
        want = {r["read_id"].encode() for r in csv.DictReader(fh)}
    q_rows = np.array([r for r in np.flatnonzero((full.run_code == ti) &
                                                 (full.barcode_code >= 0))
                       if full.read_id[int(r)] in want], dtype=np.int64)
    print(f"  {ref_rows.size:,} reference reads, {q_rows.size:,} query reads")

    def embed(man, rows):
        ds = WindowDataset(man, rows=rows, window=args.window, skip=args.skip)
        dl = make_loader(ds, batch_size=args.batch_size,
                         num_workers=args.workers, shuffle=False)
        E, L, R = [], [], []
        with torch.no_grad():
            for b in dl:
                with torch.amp.autocast("cuda", enabled=True):
                    e = enc(b["signal"].to(device), b["mask"].to(device))
                E.append(e.float().cpu()); L.append(b["barcode_label"]); R.append(b["row"])
        return torch.cat(E), torch.cat(L), torch.cat(R)

    re_, rl, _ = embed(hi, ref_rows)
    qe, ql, qrow = embed(full, q_rows)
    re_ = torch.nn.functional.normalize(re_, dim=1)
    qe = torch.nn.functional.normalize(qe, dim=1)
    classes = sorted(set(rl.tolist()))
    refs = torch.nn.functional.normalize(
        torch.stack([re_[rl == c].mean(0) for c in classes]), dim=1)
    sim = qe @ refs.T
    pred = np.array([classes[i] for i in sim.argmax(1).tolist()])
    truth = ql.numpy()
    names = {c: str(hi.barcodes[c]) for c in classes}

    M = np.zeros((len(classes), len(classes)), dtype=int)
    idx = {c: i for i, c in enumerate(classes)}
    for t, p_ in zip(truth, pred):
        M[idx[int(t)], idx[int(p_)]] += 1

    print("\n  rows: Dorado's call, columns: Myriaplex")
    hdr = "        " + "".join(f"{names[c]:>10s}" for c in classes) + "     n     agree"
    print(hdr)
    per = {}
    for c in classes:
        i = idx[c]
        n = int(M[i].sum())
        agree = float(M[i, i] / n) if n else 0.0
        per[names[c]] = {"n": n, "agreement": round(agree, 5),
                         "called_as": {names[d]: int(M[i, idx[d]]) for d in classes}}
        print(f"  {names[c]:>6s}" + "".join(f"{M[i, idx[d]]:>10d}" for d in classes)
              + f" {n:>9,}  {agree:.4f}")
    overall = float(np.trace(M) / M.sum())
    print(f"\n  overall agreement {overall:.5f} on {int(M.sum()):,} reads")

    Path(args.out).write_text(json.dumps({
        "experiment": "confusion_vs_dorado",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(), "hardware": hardware(device),
        "config": vars(args), "test_run": test_run,
        "classes": [names[c] for c in classes],
        "matrix_rows_dorado_cols_myriaplex": M.tolist(),
        "per_barcode": per, "overall_agreement": round(overall, 5),
        "note": ("Rows are Dorado's calls, columns are Myriaplex's. Neither is "
                 "ground truth: no independent per-read labels exist for this "
                 "release, so an off-diagonal cell means the two tools differ, "
                 "not that Myriaplex is wrong."),
    }, indent=2, default=str), encoding="utf-8")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
