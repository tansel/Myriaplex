"""Can Myriaplex read SeqTagger's barcodes by enrolment alone?

The question a co-author raised, and the one that decides whether "barcode
agnostic" is a claim this method can carry. The existing comparison runs
SeqTagger on Oxford Nanopore's kit and reports it at chance, which invites the
answer that the kit's barcodes were never in its training set. The symmetric
test is to point Myriaplex at SeqTagger's own barcodes, on SeqTagger's own
published data, with the encoder frozen and the barcodes added to the index by
enrolment.

Reference labels are SeqTagger's own calls on its own data, kept only above its
own reporting threshold of median baseQ 50. There are no per-read labels for
this release, so this measures agreement with SeqTagger, not accuracy. On its
own data that is the best reference available, and SeqTagger scores 1.0 against
it by construction, so the number to read is ours.

**The split inflates, deliberately.** batch0 and batch1 are sequential files
from one flow cell, so enrolling on one and scoring on the other is a within-run
split, which this project elsewhere argues against. It is used here because it
makes the result an upper bound: if an optimistic split still gives a poor
number, the conclusion is safe. A good number would need a harder split before
it could be believed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from myriaplex.io import Manifest, WindowDataset, make_loader          # noqa: E402
from myriaplex.model import (                                          # noqa: E402
    build_encoder, config_from_checkpoint, encoder_state_from_checkpoint)
from myriaplex.train import git_commit, hardware                       # noqa: E402


def load_calls(path: str, min_baseq: float) -> dict[str, str]:
    """SeqTagger's own calls, above its own reporting threshold."""
    out, low = {}, 0
    with gzip.open(path, "rt") as fh:
        h = fh.readline().rstrip("\n").split("\t")
        bi, qi = h.index("barcode"), h.index("baseQ")
        for line in fh:
            p = line.rstrip("\n").split("\t")
            try:
                q = float(p[qi])
            except (ValueError, IndexError):
                continue
            if q < min_baseq:
                low += 1
                continue
            d = "".join(c for c in p[bi] if c.isdigit()).lstrip("0")
            if d:
                out[p[0]] = d
    print(f"  {len(out):,} calls above baseQ {min_baseq}, {low:,} below")
    return out


def embed(enc, man, rows, window, skip, device, batch, workers):
    ds = WindowDataset(man, rows=rows, window=window, skip=skip)
    dl = make_loader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    E, R = [], []
    with torch.no_grad():
        for b in dl:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                e = enc(b["signal"].to(device), b["mask"].to(device))
            E.append(e.float().cpu()); R.append(b["row"])
    return torch.cat(E), torch.cat(R)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--calls", required=True, help="SeqTagger demux tsv.gz on this data")
    ap.add_argument("--min-baseq", type=float, default=50.0)
    ap.add_argument("--enrol-file", default="batch0",
                    help="substring of the file enrolled from; the rest is scored")
    ap.add_argument("--max-enrol", type=int, default=0, help="0 = every available read")
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu")
    enc = build_encoder(config_from_checkpoint(ck))
    enc.load_state_dict(encoder_state_from_checkpoint(ck), strict=True)
    enc = enc.to(device).eval()

    man = Manifest.load(args.manifest)
    ids = [r.decode() if isinstance(r, bytes) else str(r) for r in man.read_id]
    files = [f if isinstance(f, str) else f.decode() for f in man.files]
    fidx = man.file_idx[:]
    calls = load_calls(args.calls, args.min_baseq)

    enrol_files = {i for i, f in enumerate(files) if args.enrol_file in os.path.basename(f)}
    if not enrol_files:
        raise SystemExit(f"no manifest file matches {args.enrol_file!r}; files: "
                         f"{[os.path.basename(f) for f in files]}")
    have = np.array([r in calls for r in ids])
    is_enrol = np.isin(fidx, list(enrol_files))
    e_rows = np.where(have & is_enrol)[0]
    q_rows = np.where(have & ~is_enrol)[0]
    print(f"  enrol from {sorted(os.path.basename(files[i]) for i in enrol_files)}: "
          f"{len(e_rows):,} reads;  score on the rest: {len(q_rows):,} reads")
    if len(q_rows) < 100:
        raise SystemExit("too few reads to score")

    lab_e = np.array([calls[ids[r]] for r in e_rows])
    lab_q = np.array([calls[ids[r]] for r in q_rows])
    classes = sorted(set(lab_e) & set(lab_q))
    print(f"  SeqTagger barcodes present in both halves: {classes}")

    if args.max_enrol:
        keep = []
        rng = np.random.default_rng(args.seed)
        for c in classes:
            idx = np.where(lab_e == c)[0]
            keep += list(rng.choice(idx, min(args.max_enrol, idx.size), replace=False))
        e_rows, lab_e = e_rows[sorted(keep)], lab_e[sorted(keep)]
        print(f"  capped enrolment to {args.max_enrol} per barcode: {len(e_rows):,} reads")

    ee, er = embed(enc, man, e_rows, args.window, args.skip, device,
                   args.batch_size, args.workers)
    qe, qr = embed(enc, man, q_rows, args.window, args.skip, device,
                   args.batch_size, args.workers)
    lab_e = np.array([calls[ids[r]] for r in er.numpy()])
    lab_q = np.array([calls[ids[r]] for r in qr.numpy()])

    cent = torch.stack([F.normalize(ee[lab_e == c].mean(0), dim=0) for c in classes])
    pred = np.array(classes)[(qe @ cent.T).argmax(1).numpy()]
    agree = float((pred == lab_q).mean())

    mq = Counter(lab_q); mp = Counter(pred); n = len(lab_q)
    chance_marg = sum((mq[c] / n) * (mp[c] / n) for c in classes)
    per = {c: round(float((pred[lab_q == c] == c).mean()), 5) for c in classes}

    print(f"\n  agreement with SeqTagger on its own data: {agree:.5f}")
    print(f"  chance: {1/len(classes):.4f} uniform, {chance_marg:.4f} from marginals")
    print(f"  per barcode: {per}")

    rec = {
        "experiment": "myriaplex_on_seqtagger_data",
        "question": ("Can Myriaplex read SeqTagger's barcodes by enrolment alone, "
                     "with the encoder frozen? The symmetric test to running "
                     "SeqTagger on Oxford Nanopore's kit."),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(), "hardware": hardware(device),
        "config": vars(args), "seed": args.seed,
        "n_enrol": int(len(e_rows)), "n_scored": int(len(q_rows)),
        "classes": classes, "agreement": round(agree, 5),
        "chance_uniform": round(1 / len(classes), 5),
        "chance_from_marginals": round(chance_marg, 5),
        "per_barcode_agreement": per,
        "seqtagger_marginals": {c: mq[c] for c in classes},
        "myriaplex_marginals": {c: mp[c] for c in classes},
        "per_read": [{"read_id": ids[r], "myriaplex": p, "seqtagger": s}
                     for r, p, s in zip(qr.numpy(), pred, lab_q)],
        "note": ("Labels are SeqTagger's own calls above its own baseQ 50 "
                 "threshold, so this is agreement with SeqTagger and SeqTagger "
                 "scores 1.0 by construction. The enrol and score halves are "
                 "sequential files from one flow cell, so the split inflates and "
                 "the number is an upper bound."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=2, default=str))
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
