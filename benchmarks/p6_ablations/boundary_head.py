"""Does the encoder know where the barcode is?

Three arms, one question each.

  baseline  train as usual, no boundary head. The reference EER.
  probe     freeze that trained encoder, fit only a boundary head on top.
            If the embedding already carries the adapter's position, a probe
            recovers it. This asks what the encoder learned without being
            asked to learn it.
  aux       train with the boundary head on from the start, small loss weight.
            This asks whether being made to find the boundary changes the
            embedding, for better or worse.

Supervision is Dorado's own `ts` (samples trimmed before basecalling, so the
end of the adapter and barcode region) and `pa[2]` (the poly(A) end, so the
start of real transcript). Neither comes from our segmenter, so the head
cannot inherit the segmenter's errors. (The segmenter is in fact more stable
than an earlier note assumed: three variants agree within 100 samples on 84.2%
of reads, per results/segmenter_stability.json.)

Targets outside the window are masked rather than clipped. Clipping would
teach the head to answer "at the edge" for every read it cannot see, which
would look like skill and is not.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
# The DRB004 manifest spans many files and each worker holds descriptors for
# the ones it touches. With the default sharing strategy that exhausts the
# per-process descriptor limit part way through an epoch.
torch.multiprocessing.set_sharing_strategy("file_system")
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myriaplex.io import Manifest, WindowDataset, collate
from myriaplex.model import SignalEncoder
from myriaplex.losses import build_head, equal_error_rate
from myriaplex.splits import make_split
from myriaplex.train import (TrainConfig, seed_everything, git_commit, hardware,
                             remap_labels, embed_split, verification_eer)


def load_boundaries(path: str, read_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Join a boundary TSV to manifest rows, returning targets and a valid mask.

    Returns (n, 2) float32 of [ts, pa2] in samples, and (n, 2) bool marking
    which of those two the BAM actually reported for that read.
    """
    want = {rid: i for i, rid in enumerate(read_ids)}
    out = np.full((read_ids.size, 2), np.nan, dtype=np.float32)
    hit = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            i = want.get(parts[0].encode() if isinstance(read_ids[0], bytes) else parts[0])
            if i is None:
                continue
            hit += 1
            ts, pa2 = int(parts[2]), int(parts[4])
            if ts > 0:
                out[i, 0] = ts
            if pa2 > 0:
                out[i, 1] = pa2
    valid = np.isfinite(out)
    out = np.nan_to_num(out, nan=0.0)
    print(f"  joined {hit:,} of {read_ids.size:,} manifest reads to a boundary record")
    return out, valid


class WithBoundaries(torch.utils.data.Dataset):
    """Wraps WindowDataset and attaches the boundary target for each row.

    Targets are expressed as a fraction of the window, measured from the window
    start, so the head predicts a position it can actually see.
    """

    def __init__(self, base: WindowDataset, targets: np.ndarray,
                 valid: np.ndarray, window: int, skip: int):
        self.base, self.window, self.skip = base, window, skip
        self.targets, self.valid = targets, valid

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        row = item["row"]
        t = (self.targets[row] - self.skip) / float(self.window)
        v = self.valid[row].copy()
        # Mask anything the window does not contain. See the module docstring.
        v &= (t >= 0.0) & (t <= 1.0)
        item["bound"] = torch.tensor(t, dtype=torch.float32)
        item["bound_valid"] = torch.tensor(v, dtype=torch.bool)
        return item


def collate_b(batch):
    out = collate([{k: v for k, v in b.items()
                    if k not in ("bound", "bound_valid")} for b in batch])
    out["bound"] = torch.stack([b["bound"] for b in batch])
    out["bound_valid"] = torch.stack([b["bound_valid"] for b in batch])
    return out


def masked_mae(pred, target, valid):
    if valid.sum() == 0:
        return torch.zeros((), device=pred.device)
    return (torch.abs(pred - target) * valid).sum() / valid.sum()


def boundary_report(pred, target, valid, window, label):
    """MAE in samples, against the only baseline that matters: the constant."""
    rows = []
    for j, name in enumerate(("ts (adapter end)", "pa2 (transcript start)")):
        v = valid[:, j]
        if v.sum() < 50:
            rows.append((name, int(v.sum()), None, None))
            continue
        p, t = pred[v, j], target[v, j]
        mae = float(np.abs(p - t).mean() * window)
        const = float(np.abs(t - t.mean()).mean() * window)
        rows.append((name, int(v.sum()), mae, const))
    print(f"  --- {label} ---")
    for name, n, mae, const in rows:
        if mae is None:
            print(f"    {name:24s} n={n:<7,} too few to score")
        else:
            print(f"    {name:24s} n={n:<7,} MAE {mae:8.0f} samples   "
                  f"constant baseline {const:8.0f}   "
                  f"{'beats it' if mae < const else 'no better than constant'}")
    return rows


def run_arm(arm, man, split, cfg, model_cfg, targets, valid, seed, dev,
            frozen_state=None):
    seed_everything(seed)
    device = torch.device(dev)
    codes, class_codes = remap_labels(man.barcode_code[split.train])

    enc = SignalEncoder(**{**model_cfg,
                           "boundary_head": arm in ("probe", "aux")}).to(device)
    if frozen_state is not None:
        enc.load_state_dict(frozen_state, strict=False)
        for p in enc.parameters():
            p.requires_grad_(False)
        for p in enc.boundary.parameters():
            p.requires_grad_(True)
        enc.eval()

    head = build_head({"kind": "arcface"}, enc.embed_dim, len(class_codes)).to(device)

    base = WindowDataset(man, split.train, window=cfg.window, skip=cfg.skip,
                         seed=seed)
    ds = WithBoundaries(base, targets, valid, cfg.window, cfg.skip)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                    num_workers=cfg.num_workers, collate_fn=collate_b,
                    drop_last=True, persistent_workers=cfg.num_workers > 0)

    params = ([p for p in enc.boundary.parameters()] if frozen_state is not None
              else list(enc.parameters()) + list(head.parameters()))
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)

    lam = 0.0 if arm == "baseline" else (1.0 if arm == "probe" else args.aux_weight)
    t0 = time.time()
    for ep in range(cfg.epochs):
        tot = totb = n = 0
        for bi, b in enumerate(dl):
            sig = b["signal"].to(device, non_blocking=True)
            msk = b["mask"].to(device, non_blocking=True)
            lab = torch.as_tensor(
                np.searchsorted(class_codes, b["barcode_label"].numpy()),
                device=device)
            bt = b["bound"].to(device)
            bv = b["bound_valid"].to(device).float()

            with torch.amp.autocast("cuda", enabled=cfg.amp):
                if arm == "baseline":
                    e = enc(sig, msk)
                    # The head returns (loss, cosine), as train.py assumes too.
                    loss, _ = head(e.float(), lab)
                    lb = torch.zeros((), device=device)
                elif arm == "probe":
                    # Encoder frozen: only the boundary head learns, so the
                    # classification loss is not part of this arm at all.
                    e, pb = enc(sig, msk, with_boundaries=True)
                    lb = masked_mae(pb, bt, bv)
                    loss = lb
                else:
                    e, pb = enc(sig, msk, with_boundaries=True)
                    lb = masked_mae(pb, bt, bv)
                    cls, _ = head(e.float(), lab)
                    loss = cls + lam * lb
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()); totb += float(lb.detach()); n += 1
        print(f"    epoch {ep:2d}  loss {tot/n:.4f}  boundary {totb/n:.4f}  "
              f"{time.time()-t0:.0f}s", flush=True)

    # Evaluate: retrieval EER on the held-out run, and boundary error there.
    enc.eval()
    val_base = WindowDataset(man, split.val, window=cfg.window, skip=cfg.skip,
                             seed=seed)
    val_ds = WithBoundaries(val_base, targets, valid, cfg.window, cfg.skip)
    vdl = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                     num_workers=cfg.num_workers, collate_fn=collate_b)
    embs, labs, preds, bts, bvs = [], [], [], [], []
    with torch.no_grad():
        for b in vdl:
            sig = b["signal"].to(device); msk = b["mask"].to(device)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                if arm == "baseline":
                    e = enc(sig, msk); pb = None
                else:
                    e, pb = enc(sig, msk, with_boundaries=True)
            embs.append(e.float().cpu()); labs.append(b["barcode_label"])
            if pb is not None:
                preds.append(pb.float().cpu())
            bts.append(b["bound"]); bvs.append(b["bound_valid"])
    embs = torch.cat(embs); labs = torch.cat(labs)
    ver = verification_eer(embs, labs, seed=seed)
    if "eer" not in ver:
        # Not enough usable pairs. Report it rather than letting a missing
        # number turn into a zero further down.
        print(f"    EER not computable: {ver.get('error')}")
        eer = float("nan")
    else:
        eer = float(ver["eer"])
    rows = None
    if preds:
        rows = boundary_report(torch.cat(preds).numpy(), torch.cat(bts).numpy(),
                               torch.cat(bvs).numpy(), cfg.window, arm)
    return {"arm": arm, "val_eer": eer, "verification": ver, "boundary": rows,
            "state": enc.state_dict() if arm == "baseline" else None,
            "wall_s": time.time() - t0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--boundaries", required=True)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--max-reads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="boundary_head")
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    targets, valid = load_boundaries(args.boundaries, man.read_id)
    if valid.any(axis=1).sum() < 1000:
        raise SystemExit("too few reads carry a boundary record to train on")

    split = make_split(man, protocol="cross_run", seed=args.seed)
    # Keep only reads that actually carry a boundary record, so the arms are
    # scored on the same reads and the probe is not fed rows it cannot learn.
    has = valid.any(axis=1)
    split.train = split.train[has[split.train]]
    split.val = split.val[has[split.val]]
    if args.max_reads:
        rng = np.random.default_rng(args.seed)
        for name in ("train", "val"):
            rows = getattr(split, name)
            if rows.size > args.max_reads:
                setattr(split, name,
                        np.sort(rng.choice(rows, args.max_reads, replace=False)))
    print(f"  train {split.train.size:,}  val {split.val.size:,}")
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                      window=args.window, skip=args.skip, device=args.device,
                      num_workers=args.num_workers)
    model_cfg = {"embed_dim": 192}

    results, frozen = [], None
    for arm in ("baseline", "probe", "aux"):
        print(f"\n=== arm {arm} ===", flush=True)
        r = run_arm(arm, man, split, cfg, model_cfg, targets, valid,
                    args.seed, args.device,
                    frozen_state=frozen if arm == "probe" else None)
        if arm == "baseline":
            frozen = r.pop("state")
        else:
            r.pop("state", None)
        results.append(r)

    print("\n=== summary ===")
    print(f"  {'arm':10s} {'val EER':>9s}")
    for r in results:
        print(f"  {r['arm']:10s} {r['val_eer']:9.4f}")

    rec = {"experiment": args.tag, "commit": git_commit(), "seed": args.seed,
           "hardware": hardware(torch.device(args.device)),
           "config": vars(args), "results": results,
           "n_train": int(split.train.size), "n_val": int(split.val.size)}
    out = Path("results") / f"{args.tag}_seed{args.seed}.json"
    out.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    print(f"\n  wrote {out}")
