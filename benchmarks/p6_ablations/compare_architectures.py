#!/usr/bin/env python3
"""Measure candidate encoders against the current one.

Parameters, peak memory, and forward and backward time on real tensor shapes.
Nothing here says anything about accuracy: it says what each variant costs, so
the accuracy experiments can be run at a matched budget rather than guessed at.
Phase 5 needs matched compute across arms, and this is where that comes from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.losses import SubCenterArcFace  # noqa: E402
from myriaplex.model import build_encoder  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

VARIANTS = {
    "current": {
        "max_dilation": 32, "stage_strides": (1, 1, 1),
        "note": "as trained: no downsampling in the trunk, 9 blocks at 1024 frames",
    },
    "strided": {
        "max_dilation": 32, "stage_strides": (1, 2, 2),
        "note": "halve the frames as channels widen, so the wide stages stop "
                "costing four times the narrow ones",
    },
    "strided_deeper": {
        "max_dilation": 32, "stage_strides": (1, 2, 2), "blocks_per_stage": 4,
        "note": "spend what striding saves on depth instead of resolution",
    },
    "strided_slim": {
        "max_dilation": 32, "stage_strides": (1, 2, 2),
        "stage_channels": (128, 256, 384),
        "note": "striding plus a narrower final stage",
    },
}


def measure(cfg: dict, batch: int, window: int, device: torch.device,
            n_classes: int = 24, iters: int = 12) -> dict:
    enc = build_encoder(cfg).to(device)
    head = SubCenterArcFace(enc.embed_dim, n_classes).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-4)

    x = torch.randn(batch, 1, window, device=device)
    m = torch.ones(batch, window, dtype=torch.bool, device=device)
    y = torch.randint(0, n_classes, (batch,), device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    for _ in range(3):                      # warm up, exclude allocator noise
        loss, _ = head(enc(x, m), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        loss, _ = head(enc(x, m), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters

    with torch.no_grad():
        t1 = time.perf_counter()
        for _ in range(iters):
            enc(x, m)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_fwd = (time.perf_counter() - t1) / iters

    out = {
        "parameters": enc.n_parameters(),
        "receptive_field_samples": enc.receptive_field(),
        "trunk_stride": enc.trunk_stride,
        "frames_at_pool": window // (enc.downsample_factor * enc.trunk_stride),
        "step_ms": round(dt * 1000, 1),
        "forward_ms": round(dt_fwd * 1000, 1),
        "reads_per_s_train": round(batch / dt, 1),
        "reads_per_s_infer": round(batch / dt_fwd, 1),
    }
    if device.type == "cuda":
        out["peak_memory_gb"] = round(
            torch.cuda.max_memory_allocated(device) / 1e9, 2)
    del enc, head, opt, x, m, y
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "arch_comparison.json"))
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gpu = (torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    print(f"device {device} ({gpu}), batch {args.batch}, window {args.window}\n")

    rows = {}
    for name, cfg in VARIANTS.items():
        note = cfg.pop("note")
        r = measure(dict(cfg), args.batch, args.window, device)
        r["note"] = note
        r["config"] = cfg
        rows[name] = r
        print(f"{name:16s} {r['parameters']:>11,}  "
              f"pool frames {r['frames_at_pool']:>5}  "
              f"step {r['step_ms']:>7.1f} ms  "
              f"train {r['reads_per_s_train']:>7.1f} rd/s  "
              f"peak {r.get('peak_memory_gb', 0):>5.2f} GB")

    base = rows["current"]
    print("\nagainst current:")
    for name, r in rows.items():
        if name == "current":
            continue
        print(f"  {name:16s} params x{r['parameters'] / base['parameters']:.2f}  "
              f"speed x{base['step_ms'] / r['step_ms']:.2f}  "
              f"memory x{r.get('peak_memory_gb', 1) / base.get('peak_memory_gb', 1):.2f}")

    record = {
        "experiment": "architecture_cost_comparison",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu, "batch": args.batch, "window": args.window,
        "note": ("Cost only. Says nothing about accuracy, and exists so the "
                 "accuracy experiments can be matched on compute."),
        "variants": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
