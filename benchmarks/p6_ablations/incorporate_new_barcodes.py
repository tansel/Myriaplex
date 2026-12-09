"""When enrolment is not enough, how little retraining does a new barcode need?

The boundary this project has measured: a barcode the encoder already knows can
be enrolled from a single read and reaches 99.97% of a full index, while a
barcode design the encoder has never seen reaches 0.163 at one read and 0.359
with every read available. The first case needs no weights to move. The second
does.

This asks how few weights. Starting from a checkpoint trained with six of
twenty-four barcodes never shown to it, each arm unfreezes a different depth of
the network and updates on the six new barcodes, then reports two numbers that
have to be read together:

  new    accuracy on the six barcodes being added
  old    accuracy retained on the eighteen the encoder already had

The second matters because this encoder is known to forget. Letting the trunk
train on a different objective collapsed retrieval from 0.994 to 0.522 in the
multi-head experiment, so an arm that learns the new barcodes and loses the old
ones is not a solution. Replay mixes a sample of old-barcode reads into the
update to test whether that is enough to hold them.

Cross-run throughout: update on the reference run, score on a run neither the
original training nor the update ever saw.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from myriaplex.io import Manifest, WindowDataset, make_loader        # noqa: E402
from myriaplex.losses import SubCenterArcFace                        # noqa: E402
from myriaplex.model import (                                        # noqa: E402
    build_encoder, config_from_checkpoint, encoder_state_from_checkpoint)
from myriaplex.train import git_commit, hardware                     # noqa: E402

ARMS = ("none", "proj", "pool_proj", "last_stage", "all")


def set_trainable(enc, arm: str) -> dict:
    """Freeze everything, then unfreeze by depth. Returns what moved."""
    for p in enc.parameters():
        p.requires_grad = False
    groups: list[nn.Module] = []
    if arm in ("proj", "pool_proj", "last_stage", "all"):
        groups += [enc.proj, enc.proj_norm]
    if arm in ("pool_proj", "last_stage", "all"):
        groups += [enc.pool, enc.trunk_norm]
    if arm == "last_stage":
        # self.trunk is a flat Sequential across stages; the last third of its
        # modules is the deepest stage, which is where class geometry sits.
        n = len(enc.trunk)
        groups += [enc.trunk[i] for i in range(n - max(1, n // 3), n)]
    if arm == "all":
        groups += [enc.stem, enc.trunk]
    for g in groups:
        for p in g.parameters():
            p.requires_grad = True
    tot = sum(p.numel() for p in enc.parameters())
    upd = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    return {"arm": arm, "parameters_total": tot, "parameters_updated": upd,
            "fraction_updated": round(upd / tot, 5)}


def embed(enc, man, rows, args, device):
    ds = WindowDataset(man, rows=rows, window=args.window, skip=args.skip)
    dl = make_loader(ds, batch_size=args.batch_size, num_workers=args.workers,
                     shuffle=False)
    E, L = [], []
    enc.eval()
    with torch.no_grad():
        for b in dl:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                e = enc(b["signal"].to(device), b["mask"].to(device))
            E.append(e.float().cpu()); L.append(b["barcode_label"])
    return torch.cat(E), torch.cat(L)


def score(enc, man, ref_rows, qry_rows, new_codes, args, device):
    re_, rl = embed(enc, man, ref_rows, args, device)
    qe, ql = embed(enc, man, qry_rows, args, device)
    classes = sorted(torch.unique(rl).tolist())
    cent = torch.stack([F.normalize(re_[rl == c].mean(0), dim=0) for c in classes])
    pred = torch.tensor(classes)[(qe @ cent.T).argmax(1)]
    isnew = torch.tensor([int(c) in new_codes for c in ql.tolist()])
    acc = lambda m: float((pred[m] == ql[m]).float().mean()) if m.any() else float("nan")
    return {"new": round(acc(isnew), 5), "old": round(acc(~isnew), 5),
            "all": round(acc(torch.ones_like(isnew, dtype=torch.bool)), 5),
            "n_new": int(isnew.sum()), "n_old": int((~isnew).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--train-record", required=True,
                    help="the p2_train json naming result.holdout_barcodes")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--reference-run", required=True)
    ap.add_argument("--query-run", required=True)
    ap.add_argument("--new-reads", type=int, default=200,
                    help="reads per new barcode available for the update")
    ap.add_argument("--replay", type=int, default=0,
                    help="reads per old barcode mixed in; 0 disables replay")
    ap.add_argument("--ref-per-class", type=int, default=500)
    ap.add_argument("--max-query", type=int, default=60000)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = config_from_checkpoint(ck)
    enc = build_encoder(cfg)
    enc.load_state_dict(encoder_state_from_checkpoint(ck), strict=True)
    enc = enc.to(device)

    man = Manifest.load(args.manifest)
    names = [b.decode() if isinstance(b, bytes) else str(b) for b in man.barcodes]
    held = set(json.load(open(args.train_record))["result"]["holdout_barcodes"])
    new_codes = {i for i, n in enumerate(names) if n in held}
    if not new_codes:
        raise SystemExit(f"none of {held} found in manifest barcodes {names[:6]}...")
    runs = np.array([r.decode() if isinstance(r, bytes) else str(r) for r in man.runs])
    rc, bc = man.run_code[:], man.barcode_code[:]
    ref_code = int(np.where(runs == args.reference_run)[0][0])
    qry_code = int(np.where(runs == args.query_run)[0][0])
    print(f"  {len(new_codes)} new barcodes: {sorted(held)}")

    def pick(run_code, codes, n):
        out = []
        for c in codes:
            idx = np.where((rc == run_code) & (bc == c))[0]
            if len(idx) > n:
                idx = rng.choice(idx, n, replace=False)
            out.append(idx)
        return np.sort(np.concatenate(out)) if out else np.array([], dtype=np.int64)

    old_codes = sorted(set(int(c) for c in np.unique(bc[bc >= 0])) - new_codes)
    upd_rows = pick(ref_code, sorted(new_codes), args.new_reads)
    if args.replay:
        upd_rows = np.sort(np.concatenate([upd_rows, pick(ref_code, old_codes, args.replay)]))
    ref_rows = pick(ref_code, sorted(new_codes) + old_codes, args.ref_per_class)
    q_rows = np.where(rc == qry_code)[0]
    if len(q_rows) > args.max_query:
        q_rows = np.sort(rng.choice(q_rows, args.max_query, replace=False))
    print(f"  update on {len(upd_rows):,} reads, index from {len(ref_rows):,}, "
          f"score {len(q_rows):,} on {args.query_run}")

    frozen = set_trainable(enc, args.arm)
    print(f"  arm {args.arm}: {frozen['parameters_updated']:,} of "
          f"{frozen['parameters_total']:,} parameters update "
          f"({100*frozen['fraction_updated']:.1f}%)")

    before = score(enc, man, ref_rows, q_rows, new_codes, args, device)
    print(f"  before: new {before['new']:.4f}  old {before['old']:.4f}")

    hist = []
    if args.arm != "none":
        n_cls = int(bc.max()) + 1
        arc = SubCenterArcFace(cfg.get("embed_dim", 192), n_cls).to(device)
        # warm start the new class centres from their enrolled embeddings, so
        # the head does not begin by fighting the encoder it is attached to
        with torch.no_grad():
            e0, l0 = embed(enc, man, upd_rows, args, device)
            for c in sorted(new_codes):
                m = l0 == c
                if m.any() and hasattr(arc, "weight"):
                    v = F.normalize(e0[m].mean(0), dim=0)
                    if arc.weight.dim() == 3:
                        arc.weight.data[:, c, :] = v.to(device)
                    else:
                        arc.weight.data[c] = v.to(device)
        params = [p for p in enc.parameters() if p.requires_grad] + list(arc.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        ds = WindowDataset(man, rows=upd_rows, window=args.window, skip=args.skip)
        dl = make_loader(ds, batch_size=args.batch_size, num_workers=args.workers,
                         shuffle=True)
        for ep in range(args.epochs):
            enc.train(); t0 = time.time(); tot = seen = 0.0
            for b in dl:
                # index on CPU, then move: a mask built on the GPU cannot index
                # a CPU tensor, and the dataloader hands these back on CPU
                lab_cpu = b["barcode_label"]
                keep = lab_cpu >= 0
                if keep.sum() < 2:
                    continue
                sig = b["signal"][keep].to(device, non_blocking=True)
                msk = b["mask"][keep].to(device, non_blocking=True)
                lab = lab_cpu[keep].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    e = enc(sig, msk)
                    loss, _ = arc(e.float(), lab)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                scaler.step(opt); scaler.update()
                tot += float(loss) * int(keep.sum()); seen += int(keep.sum())
            hist.append({"epoch": ep, "loss": tot / max(seen, 1),
                         "seconds": round(time.time() - t0, 1)})
            print(f"    epoch {ep}  loss {hist[-1]['loss']:.4f}  {hist[-1]['seconds']}s")

    after = score(enc, man, ref_rows, q_rows, new_codes, args, device)
    print(f"  after:  new {after['new']:.4f}  old {after['old']:.4f}  "
          f"(new {after['new']-before['new']:+.4f}, old {after['old']-before['old']:+.4f})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "experiment": "incorporate_new_barcodes",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(), "hardware": hardware(device),
        "config": vars(args), "seed": args.seed,
        "new_barcodes": sorted(held), "freeze": frozen,
        "n_update_reads": int(len(upd_rows)),
        "update_seconds": round(sum(h["seconds"] for h in hist), 1),
        "train_history": hist, "before": before, "after": after,
        "note": ("Cross-run: updated on the reference run, scored on a run "
                 "neither the original training nor the update saw. 'old' is the "
                 "eighteen barcodes the encoder already had and is the forgetting "
                 "check; an arm that gains on new and loses on old has not "
                 "solved the problem."),
    }, indent=2, default=str))
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
