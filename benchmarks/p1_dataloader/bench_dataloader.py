#!/usr/bin/env python3
"""Phase 1 acceptance: is the dataloader fast enough, and does it stay flat?

Two questions, both answered with the model stubbed out so that what is being
timed is the data path and nothing else:

  throughput  reads per second, compared against what training will consume
  memory      resident set size sampled across an epoch, to show that nothing
              accumulates read by read

Writes a JSON record to results/ with the commit, config, hardware and seed, so
every number here can be recomputed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.io import CHEMISTRIES, Manifest, WindowDataset, make_loader  # noqa: E402
from myriaplex.splits import make_split  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def git_commit() -> str:
    """The commit this tree came from.

    git is not installed on the GPU boxes and there is no sudo to install it,
    so sync.sh stamps the commit into a COMMIT file and that is read here. A
    record with no commit is an incomplete record, so this must not silently
    return unknown when the stamp exists.
    """
    try:
        out = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=10)
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        pass
    stamp = os.path.join(ROOT, "COMMIT")
    if os.path.exists(stamp):
        with open(stamp) as fh:
            return fh.read().strip()
    return "unknown"


def hardware() -> dict:
    hw = {"host": os.uname().nodename, "cpu_count": os.cpu_count()}
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    hw["ram_gb"] = round(int(line.split()[1]) / 1e6, 1)
                    break
    except Exception:
        pass
    try:
        import torch
        hw["gpus"] = [torch.cuda.get_device_name(i)
                      for i in range(torch.cuda.device_count())]
    except Exception:
        hw["gpus"] = []
    hw["note"] = ("Data pipeline timing only. This is not a throughput number "
                  "for the paper; those are measured on the A4000.")
    return hw


def rss_gb() -> float:
    """Resident memory of this process and its dataloader workers."""
    total = 0
    try:
        pids = [os.getpid()]
        out = subprocess.run(["pgrep", "-P", str(os.getpid())],
                             capture_output=True, text=True, timeout=5)
        pids += [int(p) for p in out.stdout.split() if p.strip()]
        for pid in pids:
            try:
                with open(f"/proc/{pid}/statm") as fh:
                    total += int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            except OSError:
                continue
    except Exception:
        return float("nan")
    return round(total / 1e9, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "manifest.npz"))
    ap.add_argument("--protocol", default="cross_run",
                    help="cross_run, cross_lab, cross_chemistry or random_read")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-batches", type=int, default=200,
                    help="0 for a full epoch")
    ap.add_argument("--target-reads-per-s", type=float, default=3000.0,
                    help="what training is expected to consume; the bar to clear")
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "all"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    print(f"manifest: {len(man)} reads, {man.n_labelled} labelled, "
          f"{len(man.barcodes)} barcodes, {len(man.runs)} runs", flush=True)

    split_record = None
    if args.split == "all":
        rows = np.arange(len(man), dtype=np.int64)
    else:
        sp = make_split(man, args.protocol, args.seed)
        split_record = sp.record()
        rows = getattr(sp, args.split)
        print(f"split: {sp}", flush=True)
        for n in sp.notes:
            print(f"  note: {n}", flush=True)

    ds = WindowDataset(man, rows=rows, window=args.window)
    loader = make_loader(ds, batch_size=args.batch_size,
                         num_workers=args.num_workers, shuffle=True,
                         seed=args.seed)

    print(f"iterating {len(ds)} reads with {args.num_workers} workers", flush=True)
    mem, n_reads, n_batches = [], 0, 0
    shapes_ok, fields_seen = True, None
    t_start = time.perf_counter()
    first_batch_s = None

    for batch in loader:
        if n_batches == 0:
            first_batch_s = time.perf_counter() - t_start
            fields_seen = sorted(batch.keys())
            shapes_ok = (batch["signal"].shape[1] == 1
                         and batch["signal"].shape[2] == args.window
                         and batch["mask"].shape[1] == args.window)
        n_reads += batch["signal"].shape[0]
        n_batches += 1
        if n_batches % 20 == 0:
            mem.append({"batch": n_batches, "reads": n_reads, "rss_gb": rss_gb()})
        if args.max_batches and n_batches >= args.max_batches:
            break

    elapsed = time.perf_counter() - t_start
    # Exclude worker startup so the rate reflects steady state.
    steady = max(elapsed - (first_batch_s or 0.0), 1e-9)
    reads_per_s = n_reads / steady

    rss = [m["rss_gb"] for m in mem if m["rss_gb"] == m["rss_gb"]]
    drift = round(rss[-1] - rss[0], 3) if len(rss) >= 2 else None
    # A pipeline that leaks grows steadily. Allow a little slack for allocator
    # noise, but flag anything that trends upward across the pass.
    memory_flat = drift is not None and drift < 0.5

    record = {
        "phase": 1,
        "experiment": "p1_dataloader_throughput",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "hardware": hardware(),
        "seed": args.seed,
        "config": vars(args),
        "split": split_record,
        "manifest_summary": man.summary(),
        "measured": {
            "reads": n_reads,
            "batches": n_batches,
            "elapsed_s": round(elapsed, 3),
            "worker_startup_s": round(first_batch_s or 0.0, 3),
            "reads_per_s": round(reads_per_s, 1),
            "batches_per_s": round(n_batches / steady, 2),
            "rss_start_gb": rss[0] if rss else None,
            "rss_end_gb": rss[-1] if rss else None,
            "rss_drift_gb": drift,
            "rss_trace": mem,
        },
        "acceptance": {
            "yields_required_fields": fields_seen == sorted(
                ["signal", "mask", "barcode_label", "run_id", "chemistry", "row"]),
            "fields_seen": fields_seen,
            "shapes_correct": bool(shapes_ok),
            "throughput_target_reads_per_s": args.target_reads_per_s,
            "throughput_met": bool(reads_per_s >= args.target_reads_per_s),
            "memory_flat": bool(memory_flat),
        },
        "chemistry_vocab": list(CHEMISTRIES),
    }

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = f"_{args.tag}" if args.tag else ""
    dst = os.path.join(ROOT, "results", f"p1_dataloader_{stamp}{tag}.json")
    with open(dst, "w") as fh:
        json.dump(record, fh, indent=2)

    print(json.dumps(record["measured"] | record["acceptance"], indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
