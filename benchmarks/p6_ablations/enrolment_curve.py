"""How few reads does it take to build a working index?

The distinction this experiment exists to draw. S2 held six of ninety-six
barcodes out of training entirely and then enrolled them, which asks whether a
barcode design the encoder has never seen can be added: 0.163 at one shot,
0.359 with every read available. That is a negative result and it stands.

This asks the other question, which is the one a laboratory actually faces: for
barcodes the encoder already knows, how many reads are needed to build or
refine the index entry? The encoder is frozen, entries are built from k reads
drawn from the training run, and scoring happens on a sequencing run the model
never saw. No weights move at any point.

Cross-run throughout: enrol on PolyA_1, score on PolyA_2. Small k is resampled
several times per seed because the draw matters more than the seed when k is 1.
"""
from __future__ import annotations

import argparse
import json
import sys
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


def embed(enc, man, rows, window, skip, device, batch, workers):
    ds = WindowDataset(man, rows=rows, window=window, skip=skip)
    dl = make_loader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    E, L, R = [], [], []
    with torch.no_grad():
        for b in dl:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                e = enc(b["signal"].to(device), b["mask"].to(device))
            E.append(e.float().cpu()); L.append(b["barcode_label"]); R.append(b["row"])
    return torch.cat(E), torch.cat(L), torch.cat(R)


def norm_bc(v):
    d = "".join(c for c in str(v) if c.isdigit())
    return d.lstrip("0") or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest-full", required=True)
    ap.add_argument("--manifest-hiconf", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--query-ids")
    ap.add_argument("--test-run", default="PolyA_2")
    ap.add_argument("--shots", default="1,3,10,30,100,1000")
    ap.add_argument("--draws", type=int, default=5,
                    help="resamples of the enrolment set per shot count")
    ap.add_argument("--pool", type=int, default=4000,
                    help="reads per barcode embedded once and drawn from")
    ap.add_argument("--max-query", type=int, default=100000)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu")
    enc = build_encoder(config_from_checkpoint(ck))
    enc.load_state_dict(encoder_state_from_checkpoint(ck), strict=True)
    enc = enc.to(device).eval()

    full = Manifest.load(args.manifest_full)
    hi = Manifest.load(args.manifest_hiconf)
    runs = np.array([r.decode() if isinstance(r, bytes) else str(r) for r in full.runs])
    tc = int(np.where(runs == args.test_run)[0][0])

    # enrolment pool: high-confidence reads from the run the model trained on
    hl = hi.barcode_code[:]
    hr = hi.run_code[:]
    pool_rows = []
    for c in np.unique(hl[hl >= 0]):
        idx = np.where((hl == c) & (hr != tc))[0]
        if len(idx) > args.pool:
            idx = rng.choice(idx, args.pool, replace=False)
        pool_rows.append(np.sort(idx))
    pool_rows = np.concatenate(pool_rows)
    print(f"  enrolment pool: {len(pool_rows):,} reads from runs other than {args.test_run}")

    # query: the test run
    q_all = np.where(full.run_code[:] == tc)[0]
    if args.query_ids:
        want = {l.strip() for l in open(args.query_ids) if l.strip() and l.strip() != "read_id"}
        ids = [r.decode() if isinstance(r, bytes) else str(r) for r in full.read_id]
        q_all = np.array([i for i in q_all if ids[i] in want], dtype=np.int64)
    if len(q_all) > args.max_query:
        q_all = np.sort(rng.choice(q_all, args.max_query, replace=False))
    print(f"  query: {len(q_all):,} reads from {args.test_run}")

    pe, pl, _ = embed(enc, hi, pool_rows, args.window, args.skip, device,
                      args.batch_size, args.workers)
    qe, _, qr = embed(enc, full, q_all, args.window, args.skip, device,
                      args.batch_size, args.workers)

    dorado = {}
    ids = [r.decode() if isinstance(r, bytes) else str(r) for r in full.read_id]
    want = {ids[r] for r in qr.numpy()}
    with open(args.scores) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[0] in want:
                dorado[p[0]] = norm_bc(p[1])
    qids = [ids[r] for r in qr.numpy()]
    truth = np.array([dorado.get(i, "") for i in qids])
    ok = truth != ""
    print(f"  {ok.sum():,} query reads carry a Dorado call")

    names = [b.decode() if isinstance(b, bytes) else str(b) for b in hi.barcodes]
    classes = sorted(np.unique(pl.numpy()))
    shots = [int(s) for s in args.shots.split(",")]
    curve = []
    for k in shots:
        accs = []
        for d in range(args.draws if k <= 100 else 1):
            cents = []
            enough = True
            for c in classes:
                idx = np.where(pl.numpy() == c)[0]
                if len(idx) < k:
                    enough = False; break
                pick = rng.choice(idx, k, replace=False)
                cents.append(F.normalize(pe[pick].mean(0), dim=0))
            if not enough:
                continue
            pred = torch.stack(cents)[(qe @ torch.stack(cents).T).argmax(1)] if False else \
                np.array([norm_bc(names[classes[i]]) for i in
                          (qe @ torch.stack(cents).T).argmax(1).numpy()])
            accs.append(float((pred[ok] == truth[ok]).mean()))
        if accs:
            curve.append({"shots": k, "draws": len(accs),
                          "agreement_mean": round(float(np.mean(accs)), 5),
                          "agreement_sd": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 5),
                          "agreement_min": round(float(np.min(accs)), 5),
                          "agreement_max": round(float(np.max(accs)), 5)})
            print(f"    {k:>5} reads per barcode: {curve[-1]['agreement_mean']:.5f}"
                  f" +/- {curve[-1]['agreement_sd']:.5f}"
                  f"  ({curve[-1]['draws']} draws)")

    # every pooled read, the ceiling this encoder can reach
    cents = torch.stack([F.normalize(pe[pl.numpy() == c].mean(0), dim=0) for c in classes])
    pred = np.array([norm_bc(names[classes[i]]) for i in (qe @ cents.T).argmax(1).numpy()])
    ceiling = float((pred[ok] == truth[ok]).mean())
    print(f"    all pooled reads: {ceiling:.5f}")

    rec = {
        "experiment": "enrolment_curve_in_vocabulary",
        "question": ("For barcodes the encoder already knows, how few reads are "
                     "needed to build the index entry? Distinct from S2, which "
                     "held barcodes out of training entirely."),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(), "hardware": hardware(device),
        "config": vars(args), "seed": args.seed,
        "n_enrolment_pool": int(len(pool_rows)), "n_query_scored": int(ok.sum()),
        "curve": curve, "agreement_all_pooled_reads": round(ceiling, 5),
        "note": ("Encoder frozen throughout, no weight is updated. Enrolment "
                 "reads come from runs other than the scored one, so the split "
                 "is cross-run. Labels are Dorado's calls, so this is agreement, "
                 "not accuracy."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=2, default=str))
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
