#!/usr/bin/env python3
"""End-to-end throughput of our demultiplexer, on the A4000.

Measured on the A4000 and nowhere else, because that is SeqTagger's published
benchmark hardware and the comparison has to be like for like. A number from
the 3090 Ti would not be comparable and must not be reported.

End to end means what a user waits for: reading signal off disk, windowing and
normalising, embedding, and searching the reference index. Timing the model
alone would flatter us, since SeqTagger's own figure covers reading pod5,
basecalling the barcode region and writing a table.
"""

from __future__ import annotations

import argparse
import subprocess
import glob
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import Manifest, WindowDataset, build_manifest, make_loader  # noqa: E402
from myriaplex.model import build_encoder  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod5-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--embeddings", required=True,
                    help="used only to build the reference index")
    ap.add_argument("--manifest", required=True, help="for barcode names")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--max-reads", type=int, default=50000)
    ap.add_argument("--segment", default=None,
                    help="crop each read to its detected adapter. Adds CPU work "
                         "in the dataloader workers, which should overlap with "
                         "GPU compute; whether it actually does is the point of "
                         "measuring rather than assuming.")
    ap.add_argument("--segment-pad", type=int, default=200)
    ap.add_argument("--cpu-threads", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "p4_throughput.json"))
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        # The campus box has an 850 W supply and two cards that together ask for
        # 510 W. Sustained that fits; a 3090 transient plus the A4000 drawing
        # does not reliably. Only one card runs heavy at a time, and a timing
        # run alongside a training run would be wrong anyway: contention has
        # already cost this project 2.9% once.
        idx = device.index if device.index is not None else 0
        try:
            other = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,power.draw,name",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
            for row in other:
                gi, draw, gname = [x.strip() for x in row.split(",")]
                if int(gi) == idx:
                    continue
                if float(draw) >= 60:
                    sys.exit(f"refusing to start: GPU {gi} ({gname}) is drawing "
                             f"{draw} W. Two loaded cards risk tripping the 850 W "
                             f"supply on transients, and a contended timing run is "
                             f"not worth reporting. Wait for it to finish.")
        except (subprocess.SubprocessError, ValueError, OSError):
            print("warning: could not read the other GPU's power draw, continuing")

        name = torch.cuda.get_device_name(device)
        if "A4000" not in name:
            sys.exit(f"refusing to report GPU throughput from {name}. The "
                     f"project reports throughput on the A4000 only, so the "
                     f"comparison against SeqTagger's published hardware holds.")
    else:
        # CPU is a separate claim, about running where there is no GPU at all,
        # not a substitute for the A4000 comparison.
        import platform
        name = f"CPU ({platform.processor() or platform.machine()}, "
        name += f"{args.cpu_threads or os.cpu_count()} threads)"
        if args.cpu_threads:
            torch.set_num_threads(args.cpu_threads)
    print(f"device: {name}")

    # Index first, so its construction is not counted as per-read work.
    man_ref = Manifest.load(args.manifest)
    z = np.load(args.embeddings, allow_pickle=True)
    idx = ReferenceIndex.build(z["val_embeddings"], z["val_labels"],
                               names=man_ref.barcodes)
    print(f"reference index: {len(idx)} barcodes")

    model_cfg = torch.load(args.checkpoint, map_location="cpu",
                           weights_only=False)["model_cfg"]
    encoder = build_encoder(
        model_cfg
    ).to(device)
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["encoder"]
    encoder.load_state_dict(sd)
    encoder.eval()

    files = sorted(glob.glob(os.path.join(args.pod5_dir, "*.pod5")))
    print(f"scanning {len(files)} pod5 files")
    t_scan = time.perf_counter()
    man, _ = build_manifest([{"path": os.path.join(args.pod5_dir, "*.pod5"),
                              "lab": "bench", "chemistry": "RNA002"}],
                            verbose=False)
    scan_s = time.perf_counter() - t_scan
    print(f"manifest: {len(man)} reads in {scan_s:.1f}s")

    rows = np.arange(min(args.max_reads, len(man)), dtype=np.int64)
    ds = WindowDataset(man, rows=rows, window=args.window, skip=args.skip,
                       segment=args.segment, segment_pad=args.segment_pad)
    loader = make_loader(ds, batch_size=args.batch_size,
                         num_workers=args.num_workers, shuffle=False, seed=0)

    # Warm up so cudnn autotuning and worker startup are not counted.
    it = iter(loader)
    b = next(it)
    with torch.no_grad():
        encoder(b["signal"].to(device), b["mask"].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    n, t0 = 0, time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            sig = batch["signal"].to(device, non_blocking=True)
            msk = batch["mask"].to(device, non_blocking=True)
            emb = encoder(sig, msk).float().cpu().numpy()
            idx.assign(emb, threshold=-1.0)
            n += emb.shape[0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0

    rec = {
        "segment": args.segment,
        "segment_pad": args.segment_pad if args.segment else None,
        "experiment": "p4_throughput_ours",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": name,
        "cpu_count": os.cpu_count(),
        # Recorded because it was not, and the omission mattered. A throughput
        # number is meaningless without the network it timed: the checkpoint
        # used for the first round had no stage_strides and therefore ran the
        # wide stages at full resolution, 22.62 GOP per read against 8.20 for
        # the config the repository now carries.
        "checkpoint": args.checkpoint,
        "model_cfg": model_cfg,
        "encoder_parameters": encoder.n_parameters(),
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "window": args.window,
        "skip": args.skip,
        "n_reads": n,
        "elapsed_s": round(dt, 2),
        "reads_per_s": round(n / dt, 1),
        "reads_per_minute": round(60 * n / dt, 0),
        "manifest_scan_s": round(scan_s, 1),
        "includes": ("reading pod5, windowing, normalising, embedding and "
                     "index search; excludes the one-off manifest scan and "
                     "index construction"),
    }
    print(f"\n{n} reads in {dt:.1f}s")
    print(f"  {rec['reads_per_s']} reads/s   {rec['reads_per_minute']:.0f} reads/minute")
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
