"""Is a barcode-correlated signal in the transcript temporal, or compositional?

If a window containing no barcode still separates barcodes, two very different
mechanisms could be responsible and they call for different responses.

  A speed or dwell signature. The motor enzyme loads on the adapter, which is
  where the barcode sits, so a barcode that alters how the motor engages could
  set a translocation rate that persists through the whole molecule. That lives
  in the temporal structure of the signal.

  A composition or batch signature. Four separately prepared libraries can
  differ in degradation, in what survived preparation, or in base composition,
  which shows up in the distribution of current levels rather than in their
  order.

Shuffling separates them. A permutation of the samples destroys dwell,
autocorrelation and event structure while preserving the amplitude distribution
exactly, so:

  separability survives a shuffle -> the information is compositional
  separability collapses         -> the information is temporal

The exactness matters. Normalisation here is median centring and MAD scaling,
both computed over the window, and both are invariant under permutation. So the
shuffled arm is normalised identically to the intact one and the comparison is
not confounded by preprocessing.

Block shuffling interpolates between the two. Permuting blocks of samples keeps
structure below the block length and destroys it above, so the block size at
which separability returns says roughly what timescale carries the signal.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def shuffle_window(x: np.ndarray, block: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Permute `x` in blocks of `block` samples. block=1 is a full shuffle."""
    if block <= 1:
        return rng.permutation(x)
    n_full = x.size // block
    head = x[: n_full * block].reshape(n_full, block)
    tail = x[n_full * block:]
    head = head[rng.permutation(n_full)]
    return np.concatenate([head.reshape(-1), tail])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--skip", type=int, default=6000,
                    help="start of the window. Must clear the barcode: it ends "
                         "near sample 3,500 in RNA004 and 8,000 in RNA002.")
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--max-reads", type=int, default=24000)
    ap.add_argument("--blocks", default="0,1,320",
                    help="0 means intact. 1 is a full sample-wise shuffle. "
                         "320 samples is roughly ten bases at RNA004's rate.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", default="data/shuffle_control")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from myriaplex.io import Manifest, SignalReader

    man = Manifest.load(args.manifest)
    reader = SignalReader(man)
    rng = np.random.default_rng(args.seed)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    need = args.skip + args.window
    eligible = np.flatnonzero((man.barcode_code >= 0) & (man.n_samples >= need))
    print(f"  {eligible.size:,} reads have {need:,} samples and a label")
    if eligible.size > args.max_reads:
        eligible = np.sort(rng.choice(eligible, args.max_reads, replace=False))

    # Read every window once, then derive each arm from the same samples so the
    # arms differ only in the permutation applied.
    raw, labels, runs = [], [], []
    for r in eligible:
        sig = reader.read(int(r), need)
        if sig.size < need:
            continue
        raw.append(sig[args.skip:need].astype(np.float32))
        labels.append(int(man.barcode_code[r]))
        runs.append(int(man.run_code[r]))
    raw = np.stack(raw)
    labels = np.array(labels, dtype=np.int32)
    runs = np.array(runs, dtype=np.int16)
    print(f"  {raw.shape[0]:,} windows of {raw.shape[1]:,} samples, "
          f"{len(set(labels.tolist()))} barcodes, runs {sorted(set(runs.tolist()))}")

    arms = {}
    for b in (int(x) for x in args.blocks.split(",")):
        name = "intact" if b == 0 else f"shuffled_block{b}"
        out = work / f"{name}_skip{args.skip}_seed{args.seed}.npz"
        if b == 0:
            arr = raw
        else:
            arr = np.stack([shuffle_window(raw[i], b, rng)
                            for i in range(raw.shape[0])])
        # A permutation cannot change the median or the MAD, so the arms are
        # normalised identically downstream. Verify rather than assert it.
        m0 = np.median(raw, axis=1)
        m1 = np.median(arr, axis=1)
        same = bool(np.allclose(m0, m1))
        np.savez_compressed(out, signal=arr, label=labels, run=runs)
        arms[name] = {"path": str(out), "block": b,
                      "median_preserved": same,
                      "n_reads": int(arr.shape[0])}
        print(f"  {name:22s} -> {out.name}  median preserved: {same}",
              flush=True)

    rec = {"experiment": "shuffle_control",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "config": vars(args), "arms": arms,
           "n_barcodes": len(set(labels.tolist())),
           "note": ("Every arm derives from the same windows, so they differ "
                    "only in the permutation. A permutation preserves the "
                    "amplitude distribution exactly, so median and MAD "
                    "normalisation are identical across arms and any change in "
                    "separability is temporal structure rather than "
                    "composition.")}
    Path(args.out).write_text(json.dumps(rec, indent=2, default=str),
                              encoding="utf-8")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
