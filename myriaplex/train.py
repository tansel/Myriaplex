"""Training and the Phase 2 acceptance check.

Phase 2 asks one question: does the embedding space separate barcodes on runs
the model never saw? That is answered with a verification equal error rate and
a two dimensional projection, not with classification accuracy, because at this
point there is no index and no threshold yet.

Everything needed to recompute the reported numbers goes into the record:
per-read embeddings, labels, run ids, the split, the config, the seed, the
hardware and the commit.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn

from .io import (CHEMISTRIES, Manifest, WindowDataset, collate,
                 make_loader)
from .losses import build_head, equal_error_rate
from .model import build_encoder
from .provenance import git_commit  # noqa: F401  (re-exported for scripts)
from .splits import Split, make_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def seed_everything(seed: int) -> None:
    """Seed every source of randomness and record the seed with the result.

    cudnn.benchmark stays off: it picks algorithms by timing, which makes runs
    differ from each other for no scientific reason.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def hardware(device: torch.device) -> dict:
    hw = {"host": os.uname().nodename, "cpu_count": os.cpu_count(),
          "device": str(device)}
    if device.type == "cuda":
        i = device.index or 0
        p = torch.cuda.get_device_properties(i)
        hw["gpu_name"] = p.name
        hw["gpu_memory_gb"] = round(p.total_memory / 1e9, 2)
        hw["gpu_capability"] = f"{p.major}.{p.minor}"
    hw["torch"] = torch.__version__
    hw["cuda"] = torch.version.cuda
    return hw


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 2
    grad_clip: float = 5.0
    amp: bool = True
    num_workers: int = 8
    window: int = 4000
    # Samples to drop from the read start before the window. In this RNA002
    # data the barcode segment begins around sample 1200, so a window starting
    # at zero spends its first quarter on adapter and stall.
    skip: int = 0
    # Signal-space augmentation, applied to the training set only. Empty means
    # off, which is what every run before this one used.
    augment: dict = field(default_factory=dict)
    # Crop to the detected adapter instead of a fixed window. None keeps the
    # fixed window, which is what every result so far used. See WindowDataset
    # for why this exists: a fixed window can admit signal after the barcode,
    # and a model that learns the transcript instead scores just as well.
    segment: str | None = None
    segment_pad: int = 0
    # Resample the window to a fixed length instead of padding and masking.
    # Off by default and reported only as an ablation, because resampling
    # discards dwell time and dwell carries barcode identity.
    resample: bool = False
    # (start, stop) of a fixed region to take normalisation statistics from.
    # None keeps the window normalising itself, which is what every result
    # before 16 August used.
    norm_ref: tuple | None = None
    device: str = "cuda:0"
    log_every: int = 50
    # Embed a fixed slice of val every N epochs and record its verification
    # EER. Zero turns it off. Without this the history was train-only, so no
    # run could say whether its epoch count was right. Costs a few percent of
    # an epoch and is the only thing that makes early stopping or model
    # selection possible later.
    val_every: int = 1
    val_probe_reads: int = 4000
    # Directory for best-so-far snapshots, for inspecting a run in
    # flight. Empty disables it. Never the source of a reported number.
    snapshot_dir: str = ""
    # Evaluation uses fewer workers than training on purpose. Training survives
    # eight, because it draws from the replicate 1 fast5 set. Embedding val and
    # test opens the replicate 2 blow5 files, whose per-worker state is far
    # larger, and eight copies of it exhausted a 62 GB machine: one worker held
    # 7.79 GB resident and the kernel killed dbus-daemon along with the job.
    # Fewer workers here costs a little wall clock and nothing else, since the
    # reads and the result are identical either way.
    eval_workers: int = 3


def remap_labels(codes: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compact barcode codes to a contiguous 0..N-1 range for the head.

    The manifest's codes are global. A split may hold a subset of them, and a
    classifier head sized to the global vocabulary would carry dead rows.
    """
    present = sorted(set(int(c) for c in codes.tolist()))
    lookup = {c: i for i, c in enumerate(present)}
    return np.array([lookup[int(c)] for c in codes], dtype=np.int64), present


@torch.no_grad()
def embed_split(encoder: nn.Module, man: Manifest, rows: np.ndarray,
                cfg: TrainConfig, device: torch.device) -> dict:
    """Embed every read in a split. Returns embeddings and the metadata needed
    to recompute any metric from them."""
    encoder.eval()
    ds = WindowDataset(man, rows=rows, window=cfg.window, skip=cfg.skip,
                       segment=cfg.segment, segment_pad=cfg.segment_pad,
                       resample=cfg.resample, norm_ref=cfg.norm_ref)
    loader = make_loader(ds, batch_size=cfg.batch_size,
                         num_workers=min(cfg.num_workers, cfg.eval_workers),
                         shuffle=False, seed=0)
    embs, labels, runs, chems, rowids = [], [], [], [], []
    for batch in loader:
        sig = batch["signal"].to(device, non_blocking=True)
        msk = batch["mask"].to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=cfg.amp and device.type == "cuda"):
            e = encoder(sig, msk)
        embs.append(e.float().cpu())
        labels.append(batch["barcode_label"])
        runs.append(batch["run_id"])
        chems.append(batch["chemistry"])
        rowids.append(batch["row"])
    return {
        "embeddings": torch.cat(embs),
        "labels": torch.cat(labels),
        "runs": torch.cat(runs),
        "chemistries": torch.cat(chems),
        "rows": torch.cat(rowids),
    }


def verification_eer(embeddings: torch.Tensor, labels: torch.Tensor,
                     seed: int = 0, max_pairs: int = 200_000) -> dict:
    """EER over sampled verification pairs.

    Pairs are sampled rather than exhaustive because the full set is quadratic.
    The count is recorded so the number can be reproduced.
    """
    g = torch.Generator().manual_seed(seed)
    n = embeddings.shape[0]
    if n < 4:
        return {"error": "too few reads to form verification pairs", "n": n}

    i = torch.randint(0, n, (max_pairs,), generator=g)
    j = torch.randint(0, n, (max_pairs,), generator=g)
    keep = i != j
    i, j = i[keep], j[keep]

    e = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    scores = (e[i] * e[j]).sum(dim=1)
    same = labels[i] == labels[j]

    n_pos, n_neg = int(same.sum()), int((~same).sum())
    if n_pos == 0 or n_neg == 0:
        return {"error": "sampled pairs were all matching or all non-matching",
                "n_positive": n_pos, "n_negative": n_neg}

    eer, threshold = equal_error_rate(scores, same)
    return {
        "eer": round(eer, 5),
        "threshold_at_eer": round(threshold, 5),
        "n_pairs": int(i.numel()),
        "n_positive_pairs": n_pos,
        "n_negative_pairs": n_neg,
        "mean_score_same": round(float(scores[same].mean()), 5),
        "mean_score_different": round(float(scores[~same].mean()), 5),
    }


def project_2d(embeddings: torch.Tensor, seed: int = 0,
               max_points: int = 5000) -> dict:
    """A two dimensional projection for the acceptance figure.

    PCA, computed with an SVD, so this needs no extra dependency and is
    deterministic. It is a sanity check on structure, not a claim: PCA will
    understate separation that is real but non-linear.
    """
    g = torch.Generator().manual_seed(seed)
    n = embeddings.shape[0]
    idx = (torch.randperm(n, generator=g)[:max_points] if n > max_points
           else torch.arange(n))
    x = embeddings[idx].float()
    x = x - x.mean(dim=0, keepdim=True)
    u, s, _ = torch.linalg.svd(x, full_matrices=False)
    coords = (u[:, :2] * s[:2])
    var = (s.pow(2) / s.pow(2).sum())
    return {"method": "pca_svd",
            "indices": idx.tolist(),
            "coords": coords.tolist(),
            "explained_variance_first_two": [round(float(var[0]), 4),
                                             round(float(var[1]), 4)]}


def train(man: Manifest, split: Split, cfg: TrainConfig, model_cfg: dict,
          head_cfg: dict, seed: int, tag: str = "",
          holdout_codes: set[int] | None = None) -> dict:
    """Train the encoder.

    `holdout_codes` names barcodes that must never appear in training. Their
    reads stay in val and test, so they can be enrolled at inference and
    queried like any other barcode. That is the enrolment claim: the encoder
    has to place a barcode it has never seen near its own reference.
    """
    seed_everything(seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    if holdout_codes:
        keep = ~np.isin(man.barcode_code[split.train], list(holdout_codes))
        dropped = int((~keep).sum())
        split = Split(split.protocol, split.seed, split.train[keep], split.val,
                      split.test, groups=split.groups,
                      notes=split.notes + [
                          f"{len(holdout_codes)} barcode(s) held out of "
                          f"training entirely, dropping {dropped} training "
                          f"reads. Their reads remain in val and test so they "
                          f"can be enrolled at inference."])
        print(f"held out {len(holdout_codes)} barcodes, dropped {dropped} "
              f"training reads", flush=True)

    train_codes = man.barcode_code[split.train]
    mapped, present = remap_labels(train_codes)
    n_classes = len(present)
    code_to_class = {c: i for i, c in enumerate(present)}

    encoder = build_encoder(model_cfg).to(device)
    head = build_head(head_cfg, encoder.embed_dim, n_classes).to(device)

    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    ds = WindowDataset(man, rows=split.train, window=cfg.window, skip=cfg.skip,
                       segment=cfg.segment, segment_pad=cfg.segment_pad,
                       resample=cfg.resample, norm_ref=cfg.norm_ref,
                       augment_cfg=cfg.augment, seed=seed)
    if cfg.augment:
        print(f"augmentation on the training set: {cfg.augment}", flush=True)
    loader = make_loader(ds, batch_size=cfg.batch_size,
                         num_workers=cfg.num_workers, shuffle=True, seed=seed)
    steps_per_epoch = max(1, len(loader))
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = steps_per_epoch * cfg.warmup_epochs

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return cfg.lr * (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return cfg.lr * 0.5 * (1 + np.cos(np.pi * min(prog, 1.0)))

    label_lookup = torch.full((int(man.barcode_code.max()) + 2,), -1,
                              dtype=torch.long)
    for code, cls in code_to_class.items():
        label_lookup[code] = cls
    label_lookup = label_lookup.to(device)

    # A fixed subsample of val, embedded every epoch. Until this existed the
    # history carried only training metrics, so there was no way to tell
    # whether a run had converged, started to overfit, or should have stopped
    # earlier: validation ran once, after the last epoch. Sampled rather than
    # full because the point is a trend, and a few thousand reads give one for
    # a small fraction of an epoch.
    val_probe = None
    if cfg.val_every and split.val.size >= 64:
        g = np.random.default_rng(seed)
        k = min(cfg.val_probe_reads, split.val.size)
        val_probe = np.sort(g.choice(split.val, k, replace=False))
        print(f"validation probe: {k} reads every {cfg.val_every} epoch(s)",
              flush=True)

    history, step = [], 0
    t0 = time.time()
    best_probe = [float('inf')]   # running best probe score
    for epoch in range(cfg.epochs):
        encoder.train()
        head.train()
        running, seen, correct = 0.0, 0, 0
        for batch in loader:
            for group in opt.param_groups:
                group["lr"] = lr_at(step)

            sig = batch["signal"].to(device, non_blocking=True)
            msk = batch["mask"].to(device, non_blocking=True)
            y = label_lookup[batch["barcode_label"].to(device)]

            with torch.autocast("cuda", enabled=cfg.amp and device.type == "cuda"):
                emb = encoder(sig, msk)
            loss, logits = head(emb.float(), y)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            scaler.step(opt)
            scaler.update()

            running += float(loss.detach()) * y.numel()
            seen += y.numel()
            correct += int((logits.argmax(dim=1) == y).sum())
            step += 1

        entry = {
            "epoch": epoch,
            "loss": round(running / max(seen, 1), 5),
            "train_acc": round(correct / max(seen, 1), 5),
            "lr": round(lr_at(step), 8),
            "elapsed_s": round(time.time() - t0, 1),
        }
        msg = (f"  epoch {epoch:3d}  loss {entry['loss']:.4f}  "
               f"acc {entry['train_acc']:.4f}")

        last = epoch == cfg.epochs - 1
        if val_probe is not None and (last or epoch % cfg.val_every == 0):
            tv = time.time()
            probe = embed_split(encoder, man, val_probe, cfg, device)
            eer = verification_eer(probe["embeddings"], probe["labels"], seed)
            entry["val_eer"] = eer.get("eer")
            entry["val_probe_s"] = round(time.time() - tv, 1)
            encoder.train()
            head.train()
            if entry["val_eer"] is not None:
                msg += f"  val_eer {entry['val_eer']:.4f}"

        entry["elapsed_s"] = round(time.time() - t0, 1)
        history.append(entry)
        print(msg + f"  {entry['elapsed_s']:.0f}s", flush=True)

        # Snapshot only when the probe improves, so a long run leaves a handful
        # of files rather than one per epoch. Off unless a path is given.
        #
        # These are for looking at a run while it is still going. They must not
        # pick the model that gets reported: the Methods state that the
        # validation slice drives no model selection, and choosing the best
        # snapshot by probe score is exactly that. The reported checkpoint is
        # the one written at the end, after the last epoch, whatever the probe
        # did along the way.
        if cfg.snapshot_dir and entry.get("val_eer") is not None:
            if entry["val_eer"] < best_probe[0]:
                best_probe[0] = entry["val_eer"]
                os.makedirs(cfg.snapshot_dir, exist_ok=True)
                snap = os.path.join(
                    cfg.snapshot_dir,
                    f"snapshot_epoch{entry['epoch']:03d}_eer{entry['val_eer']:.5f}.pt")
                torch.save({"encoder": {k: v.detach().cpu()
                                        for k, v in encoder.state_dict().items()},
                            "head": {k: v.detach().cpu()
                                     for k, v in head.state_dict().items()},
                            "model_cfg": model_cfg, "head_cfg": head_cfg,
                            "barcodes": man.barcodes,
                            "epoch": entry["epoch"],
                            "val_eer": entry["val_eer"],
                            "not_for_reporting": (
                                "Chosen by a validation probe. The reported "
                                "checkpoint is the final one; selecting here "
                                "would contradict the Methods.")},
                           snap)
                print(f"    snapshot {os.path.basename(snap)}", flush=True)

    out = {"history": history, "n_classes": n_classes,
           # The head's outputs are 0..N-1 over the barcodes present in this
           # split. Anything scoring the head against manifest labels needs
           # this to get back to global codes.
           "class_codes": list(present),
           "train_seconds": round(time.time() - t0, 1)}

    for name in ("val", "test"):
        rows = getattr(split, name)
        if rows.size == 0:
            out[name] = {"skipped": "split is empty"}
            continue
        got = embed_split(encoder, man, rows, cfg, device)
        out[name] = {
            "n_reads": int(got["embeddings"].shape[0]),
            "n_barcodes": int(len(set(got["labels"].tolist()))),
            "runs": sorted(set(man.runs[r] for r in got["runs"].tolist())),
            "verification": verification_eer(got["embeddings"], got["labels"],
                                             seed=seed),
            "projection_2d": project_2d(got["embeddings"], seed=seed),
        }
        out[f"_{name}_arrays"] = got

    out["holdout_barcodes"] = (sorted(man.barcodes[c] for c in holdout_codes)
                               if holdout_codes else [])
    out["encoder"] = {
        "parameters": encoder.n_parameters(),
        "embed_dim": encoder.embed_dim,
        "receptive_field_samples": encoder.receptive_field(),
        "downsample_factor": encoder.downsample_factor,
    }
    out["_encoder_state"] = encoder.state_dict()
    out["_head_state"] = head.state_dict()
    return out


def write_record(result: dict, man: Manifest, split: Split, cfg: TrainConfig,
                 model_cfg: dict, head_cfg: dict, seed: int,
                 device: torch.device, tag: str = "") -> str:
    """Write the JSON record plus the arrays needed to recompute its metrics."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"_{tag}" if tag else ""
    base = os.path.join(ROOT, "results", f"p2_train_{stamp}{suffix}")
    os.makedirs(os.path.dirname(base), exist_ok=True)

    arrays = {}
    for name in ("val", "test"):
        got = result.pop(f"_{name}_arrays", None)
        if got is None:
            continue
        arrays[f"{name}_embeddings"] = got["embeddings"].numpy()
        arrays[f"{name}_labels"] = got["labels"].numpy()
        arrays[f"{name}_runs"] = got["runs"].numpy()
        arrays[f"{name}_rows"] = got["rows"].numpy()
        arrays[f"{name}_read_ids"] = man.read_id[got["rows"].numpy()]
    if arrays:
        np.savez_compressed(base + "_embeddings.npz", **arrays)

    torch.save({"encoder": result.pop("_encoder_state"),
                "head": result.pop("_head_state"),
                "model_cfg": model_cfg, "head_cfg": head_cfg,
                "barcodes": man.barcodes}, base + "_checkpoint.pt")

    record = {
        "phase": 2,
        "experiment": "p2_encoder_training",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "hardware": hardware(device),
        "seed": seed,
        "config": {"train": vars(cfg), "model": model_cfg, "head": head_cfg},
        "split": split.record(),
        "manifest_summary": man.summary(),
        "chemistry_vocab": list(CHEMISTRIES),
        "result": result,
        "artifacts": {
            "embeddings": os.path.basename(base + "_embeddings.npz") if arrays else None,
            "checkpoint": os.path.basename(base + "_checkpoint.pt"),
        },
        "recompute_note": (
            "Every metric here can be recomputed from the embeddings file: it "
            "holds the per-read embedding, barcode label, run id, manifest row "
            "and read id for the val and test splits."),
    }
    with open(base + ".json", "w") as fh:
        json.dump(record, fh, indent=2)
    return base + ".json"


def train_episodic(man: Manifest, split: Split, cfg: TrainConfig,
                   model_cfg: dict, epi_cfg: dict, seed: int,
                   holdout_codes: set[int] | None = None) -> dict:
    """Train the encoder with an episodic prototypical objective.

    Same encoder, same data, same split as the ArcFace path. The only thing
    that changes is what the loss asks for, which is the point: the comparison
    against the ArcFace run isolates the objective.

    There is no classifier head, so there are no per-class parameters at all
    and nothing to discard at inference. What the loop optimises is exactly
    what the index does.
    """
    from .io import EpisodeSampler
    from .losses import PrototypicalLoss

    seed_everything(seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    rows = split.train
    if holdout_codes:
        rows = rows[~np.isin(man.barcode_code[rows], list(holdout_codes))]
        print(f"held out {len(holdout_codes)} barcodes from training", flush=True)

    n_way = epi_cfg.get("n_way", 12)
    k_shot = epi_cfg.get("k_shot", 5)
    n_query = epi_cfg.get("n_query", 10)
    per_epoch = epi_cfg.get("episodes_per_epoch", 400)

    encoder = build_encoder(model_cfg).to(device)
    criterion = PrototypicalLoss(scale=epi_cfg.get("scale", 10.0)).to(device)
    opt = torch.optim.AdamW(encoder.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    ds = WindowDataset(man, rows=rows, window=cfg.window, skip=cfg.skip,
                       segment=cfg.segment, segment_pad=cfg.segment_pad,
                       augment_cfg=cfg.augment, seed=seed)
    if cfg.augment:
        print(f"augmentation on the training set: {cfg.augment}", flush=True)
    labels_local = man.barcode_code[rows]

    total_steps = per_epoch * cfg.epochs
    warmup = per_epoch * cfg.warmup_epochs

    def lr_at(step):
        if step < warmup:
            return cfg.lr * (step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return cfg.lr * 0.5 * (1 + np.cos(np.pi * min(prog, 1.0)))

    # A fixed subsample of val, embedded every epoch. Until this existed the
    # history carried only training metrics, so there was no way to tell
    # whether a run had converged, started to overfit, or should have stopped
    # earlier: validation ran once, after the last epoch. Sampled rather than
    # full because the point is a trend, and a few thousand reads give one for
    # a small fraction of an epoch.
    val_probe = None
    if cfg.val_every and split.val.size >= 64:
        g = np.random.default_rng(seed)
        k = min(cfg.val_probe_reads, split.val.size)
        val_probe = np.sort(g.choice(split.val, k, replace=False))
        print(f"validation probe: {k} reads every {cfg.val_every} epoch(s)",
              flush=True)

    history, step = [], 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        encoder.train()
        sampler = EpisodeSampler(labels_local, n_way, k_shot, n_query,
                                 per_epoch, seed=seed * 1000 + epoch)
        loader = torch.utils.data.DataLoader(
            ds, batch_sampler=sampler, num_workers=cfg.num_workers,
            collate_fn=collate, pin_memory=True,
            persistent_workers=bool(cfg.num_workers))

        running, seen, correct = 0.0, 0, 0
        n_sup = n_way * k_shot
        for batch in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            sig = batch["signal"].to(device, non_blocking=True)
            msk = batch["mask"].to(device, non_blocking=True)
            y = batch["barcode_label"].to(device)

            with torch.autocast("cuda", enabled=cfg.amp and device.type == "cuda"):
                emb = encoder(sig, msk)
            emb = emb.float()
            loss, logits = criterion(emb[:n_sup], y[:n_sup],
                                     emb[n_sup:], y[n_sup:])

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()

            qy = y[n_sup:]
            classes = torch.unique(y[:n_sup])
            remap = {int(c): i for i, c in enumerate(classes.tolist())}
            tgt = torch.tensor([remap[int(v)] for v in qy.tolist()], device=device)
            correct += int((logits.argmax(1) == tgt).sum())
            seen += tgt.numel()
            running += float(loss.detach()) * tgt.numel()
            step += 1

        history.append({"epoch": epoch,
                        "loss": round(running / max(seen, 1), 5),
                        "episode_acc": round(correct / max(seen, 1), 5),
                        "elapsed_s": round(time.time() - t0, 1)})
        print(f"  epoch {epoch:3d}  loss {history[-1]['loss']:.4f}  "
              f"episode acc {history[-1]['episode_acc']:.4f}  "
              f"{history[-1]['elapsed_s']:.0f}s", flush=True)

    out = {"history": history, "n_classes": int(np.unique(labels_local).size),
           "train_seconds": round(time.time() - t0, 1),
           "episodic": {"n_way": n_way, "k_shot": k_shot, "n_query": n_query,
                        "episodes_per_epoch": per_epoch}}

    for name in ("val", "test"):
        r = getattr(split, name)
        if r.size == 0:
            out[name] = {"skipped": "split is empty"}
            continue
        got = embed_split(encoder, man, r, cfg, device)
        out[name] = {
            "n_reads": int(got["embeddings"].shape[0]),
            "n_barcodes": int(len(set(got["labels"].tolist()))),
            "runs": sorted(set(man.runs[x] for x in got["runs"].tolist())),
            "verification": verification_eer(got["embeddings"], got["labels"], seed=seed),
            "projection_2d": project_2d(got["embeddings"], seed=seed),
        }
        out[f"_{name}_arrays"] = got

    out["holdout_barcodes"] = (sorted(man.barcodes[c] for c in holdout_codes)
                               if holdout_codes else [])
    out["encoder"] = {"parameters": encoder.n_parameters(),
                      "embed_dim": encoder.embed_dim,
                      "receptive_field_samples": encoder.receptive_field(),
                      "downsample_factor": encoder.downsample_factor}
    out["_encoder_state"] = encoder.state_dict()
    out["_head_state"] = {}
    return out
