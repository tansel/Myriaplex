"""Does our agreement with Dorado rise with Dorado's own confidence?

Labels here are Dorado's barcode calls, so agreement is not accuracy. But
Dorado records a match score per read, and a read it scored 1.0 is one where it
found an unambiguous barcode. If our disagreements concentrate where Dorado was
unsure, the residual gap is label noise rather than our error, and that can be
measured rather than argued.

References are built from high-confidence reads of the training run. Queries are
every read of the held-out run, at all confidence levels, so the stratification
is over the test set and not over what we trained on.
"""
from __future__ import annotations
import argparse, collections, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from myriaplex.io import Manifest, WindowDataset, collate, make_loader
from myriaplex.model import build_encoder
from myriaplex.train import git_commit, hardware


def embed(enc, man, rows, window, skip, device, batch, workers):
    ds = WindowDataset(man, rows=rows, window=window, skip=skip)
    dl = make_loader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    out, lab, keep = [], [], []
    with torch.no_grad():
        for b in dl:
            with torch.amp.autocast("cuda", enabled=True):
                e = enc(b["signal"].to(device), b["mask"].to(device))
            out.append(e.float().cpu()); lab.append(b["barcode_label"])
            keep.append(b["row"])
    return torch.cat(out), torch.cat(lab), torch.cat(keep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest-full", required=True)
    ap.add_argument("--manifest-hiconf", required=True)
    ap.add_argument("--scores", required=True, help="read_id, barcode, score TSV")
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--max-query", type=int, default=120000)
    ap.add_argument("--max-ref", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--query-ids", default=None,
                    help="csv with a read_id column. Restricts the queries to "
                         "exactly these reads, so a competing tool can be "
                         "scored on the same population rather than a "
                         "differently drawn sample of the same run.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("model_cfg") or ck.get("config", {}).get("model") or {"embed_dim": 192}
    enc = build_encoder(cfg).to(device).eval()
    sd = ck.get("encoder") or ck.get("model") or ck.get("state_dict")
    enc.load_state_dict(sd)
    print(f"  encoder loaded from {Path(args.checkpoint).name}")

    hi = Manifest.load(args.manifest_hiconf)
    full = Manifest.load(args.manifest_full)
    runs = list(hi.runs)
    # the checkpoint trained on all but the last run; test on the last
    test_run = runs[-1]
    ti = list(full.runs).index(test_run)
    print(f"  reference run(s): {runs[:-1]}   held-out run: {test_run}")

    rng = np.random.default_rng(0)
    ref_rows = np.flatnonzero(hi.run_code != list(hi.runs).index(test_run))
    if ref_rows.size > args.max_ref:
        ref_rows = np.sort(rng.choice(ref_rows, args.max_ref, replace=False))
    q_rows = np.flatnonzero((full.run_code == ti) & (full.barcode_code >= 0))
    if args.query_ids:
        import csv as _csv
        with open(args.query_ids, newline="", encoding="utf-8") as fh:
            rd = _csv.DictReader(fh)
            want_ids = {r["read_id"].encode() for r in rd}
        q_rows = np.array([r for r in q_rows if full.read_id[int(r)] in want_ids],
                          dtype=q_rows.dtype)
        print(f"  restricted to {q_rows.size:,} of {len(want_ids):,} requested "
              f"read ids from {args.query_ids}")
        if q_rows.size < 0.5 * len(want_ids):
            sys.exit("fewer than half the requested read ids are in the "
                     "held-out run of this manifest, so the comparison would "
                     "not be on the population it claims")
    elif q_rows.size > args.max_query:
        q_rows = np.sort(rng.choice(q_rows, args.max_query, replace=False))
    print(f"  {ref_rows.size:,} reference reads (high confidence), {q_rows.size:,} query reads (all confidences)")

    re_, rl, _ = embed(enc, hi, ref_rows, args.window, args.skip, device, args.batch_size, args.workers)
    qe, ql, qrow = embed(enc, full, q_rows, args.window, args.skip, device, args.batch_size, args.workers)

    re_ = torch.nn.functional.normalize(re_, dim=1)
    qe = torch.nn.functional.normalize(qe, dim=1)
    classes = sorted(set(rl.tolist()))
    refs = torch.stack([re_[rl == c].mean(0) for c in classes])
    refs = torch.nn.functional.normalize(refs, dim=1)
    sim = qe @ refs.T
    pred = torch.tensor([classes[i] for i in sim.argmax(1).tolist()])
    margin = (sim.topk(2, dim=1).values[:, 0] - sim.topk(2, dim=1).values[:, 1])

    # Dorado's score per query read
    want = {full.read_id[int(r)]: i for i, r in enumerate(qrow.tolist())}
    score = np.full(qrow.numel(), np.nan)
    with open(args.scores, encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3: continue
            i = want.get(p[0].encode())
            if i is not None:
                try: score[i] = float(p[2])
                except ValueError: pass
    have = np.isfinite(score)
    agree = (pred == ql).numpy()
    print(f"  matched a Dorado score for {have.sum():,} of {qrow.numel():,} queries")
    print(f"  overall agreement: {agree[have].mean():.4f}")

    buckets = [(1.0, 1.01), (0.96, 1.0), (0.92, 0.96), (0.88, 0.92), (0.0, 0.88)]
    rows = []
    print(f"\n  {'Dorado score':>16s} {'reads':>9s} {'agreement':>11s} {'our margin':>11s}")
    for lo, hi_ in buckets:
        m = have & (score >= lo) & (score < hi_)
        if m.sum() < 50: continue
        a = float(agree[m].mean()); mg = float(margin.numpy()[m].mean())
        lab = "= 1.00" if lo == 1.0 else f"{lo:.2f} to {hi_:.2f}"
        print(f"  {lab:>16s} {int(m.sum()):>9,} {a:>11.4f} {mg:>11.4f}")
        rows.append({"score_lo": lo, "score_hi": hi_, "n": int(m.sum()),
                     "agreement": round(a, 5), "mean_margin": round(mg, 5)})

    rec = {"experiment": "agreement_by_confidence", "commit": git_commit(),
           "hardware": hardware(device), "config": vars(args),
           "test_run": test_run, "n_reference": int(ref_rows.size),
           "n_query": int(qrow.numel()),
           "overall_agreement": round(float(agree[have].mean()), 5),
           "by_confidence": rows,
           "note": ("Labels are Dorado's calls, so this is agreement and not "
                    "accuracy. Reading it as accuracy requires assuming Dorado "
                    "is right, which its own score says it is not equally sure "
                    "of everywhere.")}
    Path(args.out).write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
