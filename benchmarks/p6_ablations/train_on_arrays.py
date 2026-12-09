"""Train the encoder on pre-built signal arrays and score cross-run.

The chimeric arms of `synthetic_tail_splice.py` are arrays rather than a
manifest, because their signal does not exist in any file on disk. This trains
the same encoder and objective on them, splitting by the run each host read
came from so the protocol matches everything else in this project.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myriaplex.losses import build_head
from myriaplex.model import SignalEncoder, build_encoder
from myriaplex.preprocess import prepare
from myriaplex.train import (TrainConfig, git_commit, hardware, seed_everything,
                             verification_eer)


class ArrayDataset(Dataset):
    def __init__(self, sig, lab, window, skip):
        self.sig, self.lab = sig, lab
        self.window, self.skip = window, skip

    def __len__(self):
        return self.sig.shape[0]

    def __getitem__(self, i):
        s, m = prepare(self.sig[i], window=self.window, skip=self.skip)
        return {"signal": torch.from_numpy(s), "mask": torch.from_numpy(m),
                "label": int(self.lab[i])}


def collate(b):
    return {"signal": torch.stack([x["signal"] for x in b]),
            "mask": torch.stack([x["mask"] for x in b]),
            "label": torch.tensor([x["label"] for x in b])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0,
                    help="training seed: weight init, batch order, and the "
                         "verification pair sample. Deliberately separate from "
                         "the seed that generated the data.")
    ap.add_argument("--data-seed", type=int, default=None,
                    help="the seed the input arrays were generated with. "
                         "Recorded, not used, so a record says which dataset it "
                         "trained on as well as how it trained. Holding this "
                         "fixed while varying --seed separates training noise "
                         "from data noise; the two were confounded in a first "
                         "pass where a single seed drove both.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device)
    z = np.load(args.npz)
    sig, lab, run = z["signal"], z["label"], z["run"]
    runs = sorted(set(run.tolist()))
    if len(runs) < 2:
        raise SystemExit(f"need two runs for a cross-run split, found {runs}")
    tr = run != runs[-1]
    te = ~tr
    classes = sorted(set(lab.tolist()))
    remap = {c: i for i, c in enumerate(classes)}
    print(f"  {sig.shape[0]:,} reads, {len(classes)} barcodes, "
          f"train {int(tr.sum()):,} on runs {runs[:-1]}, "
          f"test {int(te.sum()):,} on run {runs[-1]}")

    y_tr = np.array([remap[int(x)] for x in lab[tr]], dtype=np.int64)
    y_te = np.array([remap[int(x)] for x in lab[te]], dtype=np.int64)

    # Matched to the model block the other simulation arms were trained with,
    # from configs/p2_encoder.yaml, rather than SignalEncoder's own defaults.
    # Those differ (stage_strides 1,1,1 and max_dilation 16), so leaving them
    # would change the architecture as well as the data and the comparison would
    # no longer be about the signal.
    mcfg = {"embed_dim": 192, "stem_channels": 128,
            "stage_channels": [128, 256, 512], "blocks_per_stage": 3,
            "kernel_size": 5, "dilation_base": 2, "max_dilation": 32,
            "stage_strides": [1, 2, 2], "dropout": 0.0, "pool_bottleneck": 128}
    enc = build_encoder(mcfg).to(device)
    head = build_head({"kind": "arcface"}, enc.embed_dim, len(classes)).to(device)
    cfg = TrainConfig()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()),
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    dl = DataLoader(ArrayDataset(sig[tr], y_tr, args.window, args.skip),
                    batch_size=args.batch_size, shuffle=True, num_workers=3,
                    collate_fn=collate, drop_last=True)
    for ep in range(args.epochs):
        enc.train()
        tot = n = 0
        for b in dl:
            x = b["signal"].to(device); m = b["mask"].to(device)
            y = b["label"].to(device)
            with torch.amp.autocast("cuda"):
                loss, _ = head(enc(x, m).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                list(enc.parameters()) + list(head.parameters()), cfg.grad_clip)
            scaler.step(opt); scaler.update()
            tot += float(loss.detach()); n += 1
        print(f"    epoch {ep:2d}  loss {tot/max(n,1):.4f}", flush=True)

    enc.eval()
    embs, labs = [], []
    tdl = DataLoader(ArrayDataset(sig[te], y_te, args.window, args.skip),
                     batch_size=args.batch_size, shuffle=False, num_workers=3,
                     collate_fn=collate)
    with torch.no_grad():
        for b in tdl:
            with torch.amp.autocast("cuda"):
                e = enc(b["signal"].to(device), b["mask"].to(device))
            embs.append(e.float().cpu()); labs.append(b["label"])
    embs = torch.cat(embs); labs = torch.cat(labs)
    ver = verification_eer(embs, labs, seed=args.seed)

    # Retrieval accuracy against class means, which is what the paper reports.
    E = torch.nn.functional.normalize(embs, dim=1)
    refs = torch.stack([E[labs == c].mean(0) for c in range(len(classes))])
    refs = torch.nn.functional.normalize(refs, dim=1)
    pred = (E @ refs.T).argmax(1)
    acc = float((pred == labs).float().mean())

    rec = {"experiment": "train_on_arrays", "tag": args.tag,
           "commit": git_commit(), "seed": args.seed,
           "train_seed": args.seed, "data_seed": args.data_seed,
           "seeds_are_separate": args.data_seed is not None
                                 and args.data_seed != args.seed,
           "hardware": hardware(device), "config": vars(args),
           "n_barcodes": len(classes), "n_train": int(tr.sum()),
           "n_test": int(te.sum()), "test_verification": ver,
           "test_retrieval_accuracy": round(acc, 5),
           "chance": round(1.0 / len(classes), 5)}
    # Save the encoder too, so a model trained here can be applied to real
    # reads afterwards. Without it these arrays can only be scored against
    # themselves, which is the arm that proves least.
    ck_path = str(Path(args.out).with_suffix("")) + "_checkpoint.pt"
    torch.save({"encoder": enc.state_dict(),
                "model_cfg": mcfg,
                "config": {"model": mcfg},
                "tag": args.tag, "seed": args.seed}, ck_path)
    rec["artifacts"] = {"checkpoint": ck_path}

    Path(args.out).write_text(json.dumps(rec, indent=2, default=str),
                              encoding="utf-8")
    print(f"  test EER {ver.get('eer')}   retrieval accuracy {acc:.4f} "
          f"(chance {1/len(classes):.4f})")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
