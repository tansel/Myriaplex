#!/usr/bin/env python3
"""The best case an accelerator could ever give this Pi, measured without one.

An NPU takes the convolutional trunk and nothing else: the masking, the
attentive pooling, the projection, the retrieval and the signal loading all stay
on the CPU. So replacing the trunk with something that costs nothing and timing
the rest gives an upper bound on what any accelerator can deliver, on the
hardware in hand, for the price of one run.

If the bound is close to the current throughput, no accelerator is worth buying,
because the trunk was never the limit. If it is far above, the purchase has a
number behind it.

The stub is not free on purpose. It copies a feature map of the correct shape
every batch, because a real accelerator hands its output back across a bus and
that copy is a cost no design avoids. Timing against a stub that skipped the
copy would flatter the accelerator.

Also breaks the remaining time down by stage, since a ceiling is only actionable
if you know which part sets it.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import resource
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from myriaplex.io import build_manifest, WindowDataset, make_loader  # noqa: E402
from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.model import build_encoder, downsample_mask  # noqa: E402


def device_description(dev):
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "device": str(dev)}
    try:
        with open("/proc/device-tree/model") as fh:
            info["board"] = fh.read().strip("\x00").strip()
    except OSError:
        pass
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith(("model name", "hardware")):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return info


def throttled():
    try:
        import subprocess
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:
        return None


class StubbedEncoder(nn.Module):
    """The encoder with the trunk removed and a feature map handed straight in.

    Everything after the trunk is the real module, so what is timed here is
    exactly the work an accelerator would leave behind.
    """

    def __init__(self, enc, batch_size, window):
        super().__init__()
        self.enc = enc
        self.factor = enc.downsample_factor * enc.trunk_stride
        frames = -(-window // self.factor)
        ch = enc.trunk_norm.num_features
        # One prototype feature map, copied per batch so the memcpy an
        # accelerator's readback would cost is still paid.
        self.register_buffer("proto", torch.randn(batch_size, ch, frames))
        self.frames = frames

    def forward(self, signal, mask=None):
        b = signal.shape[0]
        x = self.proto[:b].clone()
        m = None
        if mask is not None:
            m = downsample_mask(mask, self.factor)
            if m.shape[1] != x.shape[2]:
                m = (m[:, :x.shape[2]] if m.shape[1] > x.shape[2]
                     else torch.nn.functional.pad(
                         m, (0, x.shape[2] - m.shape[1]), value=False))
        e = self.enc.proj(self.enc.pool(x, m))
        e = self.enc.proj_norm(e)
        return torch.nn.functional.normalize(e, p=2, dim=1)


def time_run(model, loader, index, device, stage_timing=False):
    it = iter(loader)
    with torch.no_grad():
        b = next(it)
        model(b["signal"].to(device), b["mask"].to(device))

    stages = {"dataload": 0.0, "forward": 0.0, "retrieve": 0.0}
    n = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        tl = time.perf_counter()
        for batch in loader:
            stages["dataload"] += time.perf_counter() - tl
            tf = time.perf_counter()
            emb = model(batch["signal"].to(device),
                        batch["mask"].to(device)).float().cpu().numpy()
            stages["forward"] += time.perf_counter() - tf
            tr = time.perf_counter()
            index.assign(emb, threshold=-1.0)
            stages["retrieve"] += time.perf_counter() - tr
            n += emb.shape[0]
            tl = time.perf_counter()
    dt = time.perf_counter() - t0
    return n, dt, stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signal-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-barcodes", type=int, default=24)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--max-reads", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "edge_ceiling.json"))
    args = ap.parse_args()

    device = torch.device(args.device)
    info = device_description(device)
    print(f"device: {info.get('board') or info.get('cpu') or info['machine']}")

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    encoder = build_encoder(ck["model_cfg"]).to(device)
    encoder.load_state_dict(ck["encoder"])
    encoder.eval()
    print(f"encoder: {encoder.n_parameters():,} parameters, "
          f"trunk stride {encoder.trunk_stride}, "
          f"downsample {encoder.downsample_factor * encoder.trunk_stride}x")

    patterns = [os.path.join(args.signal_dir, f"*{e}")
                for e in (".pod5", ".blow5", ".slow5", ".fast5")]
    found = [p for p in patterns if glob.glob(p)]
    if not found:
        sys.exit(f"no signal files in {args.signal_dir}")
    man, _ = build_manifest([{"path": p, "lab": "edge"} for p in found],
                            verbose=False)
    rows = np.arange(min(args.max_reads, len(man)), dtype=np.int64)
    print(f"manifest: {len(man)} reads, timing {len(rows)}")

    def fresh_loader():
        ds = WindowDataset(man, rows=rows, window=args.window, skip=args.skip)
        return make_loader(ds, batch_size=args.batch_size,
                           num_workers=args.num_workers, shuffle=False, seed=0)

    def fresh_index():
        rng = np.random.default_rng(0)
        ix = ReferenceIndex(encoder.embed_dim)
        for i in range(args.n_barcodes):
            ix.enrol(f"bc{i}", rng.normal(size=(1, encoder.embed_dim)).astype("float32"))
        return ix

    before = throttled()
    results = {}

    for name, model in (("full", encoder),
                        ("trunk_stubbed",
                         StubbedEncoder(encoder, args.batch_size, args.window).to(device).eval())):
        n, dt, stages = time_run(model, fresh_loader(), fresh_index(), device)
        rpm = 60 * n / dt
        results[name] = {"n_reads": n, "elapsed_s": round(dt, 2),
                         "reads_per_s": round(n / dt, 3),
                         "reads_per_minute": round(rpm, 1),
                         "stage_seconds": {k: round(v, 2) for k, v in stages.items()}}
        print(f"\n{name}: {n} reads in {dt:.1f}s, {rpm:.1f} reads/minute")
        for k, v in stages.items():
            print(f"    {k:<10} {v:>7.2f}s  {100*v/dt:>5.1f}%")

    after = throttled()
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    speedup = (results["trunk_stubbed"]["reads_per_minute"] /
               results["full"]["reads_per_minute"])
    print(f"\nceiling: {speedup:.1f}x, from "
          f"{results['full']['reads_per_minute']:.0f} to "
          f"{results['trunk_stubbed']['reads_per_minute']:.0f} reads/minute")
    print("No accelerator can beat that on this board, because everything it "
          "cannot take is still being timed.")

    rec = {"experiment": "edge_ceiling",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "device_info": info, "batch_size": args.batch_size,
           "num_workers": args.num_workers, "window": args.window,
           "model_cfg": ck["model_cfg"],
           "results": results, "max_speedup_from_offloading_trunk": round(speedup, 3),
           "peak_rss_mb": round(peak_mb, 1),
           "throttled_before": before, "throttled_after": after,
           "note": ("The stub keeps the mask downsample, attentive pooling, "
                    "projection, normalise, retrieval and signal loading, and "
                    "copies a feature map of the right shape each batch so the "
                    "readback an accelerator would pay for is not skipped. It "
                    "is an upper bound on offloading the trunk, not a "
                    "prediction of any particular part.")}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rec, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")
    if after and after != "throttled=0x0":
        print(f"WARNING: board reported throttling ({after}), so this is what a "
              f"throttled device did.")


if __name__ == "__main__":
    main()
