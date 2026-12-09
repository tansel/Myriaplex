#!/usr/bin/env python3
"""Throughput and memory on a small device.

Deliberately modest in what it needs: a checkpoint, a handful of signal files,
and torch. Batch sizes default low because a Pi has a few GB of RAM, not
twenty-four, and an out-of-memory kill halfway through is a worse outcome than
a slightly pessimistic number.

Reports peak resident memory alongside reads per minute, because the memory
figure is the one the paper's edge argument actually rests on.

Thermal throttling is measured too where the platform exposes it. A Pi with no
heatsink will drop its clock partway through a sustained run, and a number
taken from a throttled device should be labelled as one rather than quietly
reported as the device's capability.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import WindowDataset, build_manifest, make_loader  # noqa: E402
from myriaplex.model import build_encoder  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def device_description(dev: torch.device) -> dict:
    d = {"platform": platform.platform(), "machine": platform.machine(),
         "python": platform.python_version(), "torch": torch.__version__,
         "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads()}
    try:
        with open("/proc/device-tree/model") as fh:
            d["board"] = fh.read().strip("\x00").strip()
    except OSError:
        pass
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    d["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    if dev.type == "cuda":
        d["gpu"] = torch.cuda.get_device_name(dev)
    return d


def throttled() -> str | None:
    """Raspberry Pi exposes throttling state; anything non-zero invalidates a
    throughput number taken as the device's capability."""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signal-dir", required=True,
                    help="directory of pod5, blow5, slow5 or fast5")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-barcodes", type=int, default=24,
                    help="index size to simulate; references are random unit "
                         "vectors, since search cost depends on the count, not "
                         "the values")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--max-reads", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "edge_benchmark.json"))
    args = ap.parse_args()

    device = torch.device(args.device)
    info = device_description(device)
    print(f"device: {info.get('board') or info.get('cpu') or info['machine']}")
    print(f"torch {info['torch']} on {info['machine']}, "
          f"{info['torch_threads']} threads")

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    encoder = build_encoder(ck["model_cfg"]).to(device)
    encoder.load_state_dict(ck["encoder"])
    encoder.eval()
    n_params = encoder.n_parameters()
    print(f"encoder: {n_params:,} parameters")

    rng = np.random.default_rng(0)
    idx = ReferenceIndex(encoder.embed_dim)
    for i in range(args.n_barcodes):
        idx.enrol(f"bc{i}", rng.normal(size=(1, encoder.embed_dim)).astype("float32"))

    patterns = [os.path.join(args.signal_dir, f"*{e}")
                for e in (".pod5", ".blow5", ".slow5", ".fast5")]
    found = [p for p in patterns if glob.glob(p)]
    if not found:
        sys.exit(f"no signal files in {args.signal_dir}")
    man, _ = build_manifest([{"path": p, "lab": "edge"} for p in found],
                            verbose=False)
    print(f"manifest: {len(man)} reads")

    rows = np.arange(min(args.max_reads, len(man)), dtype=np.int64)
    ds = WindowDataset(man, rows=rows, window=args.window, skip=args.skip)
    loader = make_loader(ds, batch_size=args.batch_size,
                         num_workers=args.num_workers, shuffle=False, seed=0)

    before = throttled()
    it = iter(loader)
    with torch.no_grad():
        b = next(it)
        encoder(b["signal"].to(device), b["mask"].to(device))

    n, t0 = 0, time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            emb = encoder(batch["signal"].to(device),
                          batch["mask"].to(device)).float().cpu().numpy()
            idx.assign(emb, threshold=-1.0)
            n += emb.shape[0]
    dt = time.perf_counter() - t0
    after = throttled()

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if platform.system() == "Darwin":
        peak_mb /= 1024

    rec = {
        "experiment": "edge_benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device_info": info,
        "encoder_parameters": n_params,
        "index_barcodes": len(idx),
        "batch_size": args.batch_size,
        "window": args.window,
        "n_reads": n,
        "elapsed_s": round(dt, 2),
        "reads_per_s": round(n / dt, 2),
        "reads_per_minute": round(60 * n / dt, 1),
        "peak_rss_mb": round(peak_mb, 1),
        "throttled_before": before,
        "throttled_after": after,
    }
    print(f"\n{n} reads in {dt:.1f}s")
    print(f"  {rec['reads_per_s']} reads/s   {rec['reads_per_minute']:.0f} reads/minute")
    print(f"  peak resident memory {rec['peak_rss_mb']:.0f} MB")
    if after and after != "throttled=0x0":
        print(f"  WARNING: the board reported throttling ({after}). This number "
              f"is what a throttled device did, not what the device can do.")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
