#!/usr/bin/env python3
"""Export a handful of real reads as JSON for the signal viewer.

Small on purpose: enough reads to see what the data looks like and where the
barcode sits, few enough to embed in a single page.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

DPX = "/media/tansel/PHEAVEN2/Dev/nanopore/James/deeplexicon"
RUNS = {
    "GNXM190404": ("1to24", "SCBC_training_1to24_GNXM190404.binned.tsv",
                   "sGNXM190404.tsv"),
    "GNXM192405": ("25to48", "SCBC_training_25to48_GNXM192405.binned.tsv",
                   "sGNXM192405.tsv"),
}


def load_tsv(path, key_col=0, want=(1, 2), skip_header=False):
    out = {}
    with open(path) as fh:
        for i, line in enumerate(fh):
            if skip_header and i == 0:
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) <= max(want):
                continue
            out[p[key_col].strip()] = [p[w].strip() for w in want]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-base", default=os.path.join(DPX, "eva", "data"))
    ap.add_argument("--per-run", type=int, default=6)
    ap.add_argument("--samples", type=int, default=12000)
    ap.add_argument("--out", default="viewer_reads.json")
    args = ap.parse_args()

    import h5py
    try:
        import vbz_h5py_plugin  # noqa: F401
    except ImportError:
        pass

    reads = []
    for run_id, (rng, label_file, seg_file) in RUNS.items():
        labels = load_tsv(os.path.join(DPX, "Eva96Barcodes", "label", label_file),
                          want=(1, 2))
        segs = load_tsv(os.path.join(DPX, "Eva96Barcodes", "seg", seg_file),
                        want=(1, 2), skip_header=True)

        files = sorted(glob.glob(os.path.join(args.data_base, run_id, "*.fast5")))
        if not files:
            files = sorted(glob.glob(os.path.join(DPX, "eva", "data", run_id, "*.fast5")))
        taken = 0
        for path in files:
            if taken >= args.per_run:
                break
            with h5py.File(path, "r") as h:
                for k in list(h.keys()):
                    if taken >= args.per_run:
                        break
                    rid = k.replace("read_", "")
                    if rid not in labels or rid not in segs:
                        continue
                    g = h[k]
                    raw = g["Raw"]["Signal"][:args.samples]
                    ch = g["channel_id"]
                    digit = float(ch.attrs["digitisation"])
                    off = float(ch.attrs["offset"])
                    rngv = float(ch.attrs["range"])
                    pa = (raw.astype("float32") + off) * (rngv / digit)
                    sample_rate = float(ch.attrs.get("sampling_rate", 3012))

                    sample, barcode = labels[rid]
                    seg_start, seg_stop = segs[rid]
                    reads.append({
                        "read_id": rid,
                        "run": run_id,
                        "range": rng,
                        "sample": sample,
                        "barcode": int(barcode),
                        "seg_start": int(seg_start),
                        "seg_stop": int(seg_stop),
                        "sample_rate": sample_rate,
                        "n_total": int(g["Raw"]["Signal"].shape[0]),
                        # One decimal is well inside the noise floor and keeps
                        # the page small.
                        "signal": [round(float(v), 1) for v in pa],
                    })
                    taken += 1
        print(f"  {run_id}: {taken} reads", flush=True)

    with open(args.out, "w") as fh:
        json.dump({"reads": reads}, fh)
    print(f"wrote {args.out} with {len(reads)} reads, "
          f"{os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
