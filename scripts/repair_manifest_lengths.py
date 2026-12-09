"""Fill in n_samples where a manifest records zero.

A manifest merged from sources built at different times can carry zeros in
`n_samples` for whole runs, because the field was added to the scanners after
some of those manifests were written. The zeros are silent: nothing reads the
field on the normal training path, so the defect survives until something
filters on length and throws away a run.

That happened here. `results/manifest_r1r2_1to24.npz` records n_samples 0 for
all 427,871 reads of run GNXM374544, whose reads are in fact 23,000 to 74,000
samples long. A length filter for the post-barcode control dropped the entire
training split as a result.

This reads the true length per affected read and rewrites the field. It never
touches rows that already have a length, so it cannot silently change a value
that some earlier result depended on.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myriaplex.io import Manifest, _import_h5py, open_pod5


def true_lengths(man: Manifest, rows: np.ndarray) -> np.ndarray:
    """Read each row's real sample count, grouped by file to open each once."""
    out = np.zeros(rows.size, dtype=np.int64)
    # Visit rows grouped by file so each file is opened once, but write results
    # back at the row's own position so the caller gets them in input order.
    order = np.argsort(man.file_idx[rows], kind="stable")
    h5py = None
    fh = keys = None
    cur = -1
    for done, pos in enumerate(order, 1):
        row = int(rows[pos])
        fidx = int(man.file_idx[row])
        fmt = man.formats[fidx]
        path = man.files[fidx]
        if fidx != cur:
            if fh is not None and hasattr(fh, "close"):
                try:
                    fh.close()
                except Exception:
                    pass
            cur, keys, fh = fidx, None, None
            if fmt == "fast5":
                h5py = h5py or _import_h5py()
                fh = h5py.File(path, "r")
                keys = list(fh.keys())
            elif fmt == "pod5":
                fh = open_pod5(path)
            elif fmt in ("blow5", "slow5"):
                # pyslow5's read-id index carries no length, so one pass over
                # the records builds the whole map at once. That is far cheaper
                # than fetching each read separately.
                import pyslow5
                s5 = pyslow5.Open(path, "r")
                try:
                    fh = {r["read_id"]: int(r["len_raw_signal"])
                          for r in s5.seq_reads()}
                finally:
                    s5.close()
                print(f"    built a length map for {len(fh):,} reads", flush=True)
            print(f"  file {fidx}: {Path(path).name} ({fmt})", flush=True)
        try:
            if fmt == "fast5":
                g = fh[keys[int(man.locator[row])]]
                n = int(g["Raw"]["Signal"].shape[0])
            elif fmt == "pod5":
                rid = man.read_id[row].decode()
                n = int(next(fh.reads(selection=[rid])).signal.shape[0])
            elif fmt in ("blow5", "slow5"):
                n = int(fh.get(man.read_id[row].decode(), 0))
            else:
                n = 0
        except Exception as exc:
            print(f"    row {row}: could not read length ({exc})")
            n = 0
        out[pos] = n
        if done % 50000 == 0:
            print(f"    {done:,} of {rows.size:,}", flush=True)
    if fh is not None and hasattr(fh, "close"):
        try:
            fh.close()
        except Exception:
            pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=None,
                    help="defaults to rewriting the manifest in place, after "
                         "keeping a .bak copy")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    man = Manifest.load(args.manifest)
    bad = np.flatnonzero(man.n_samples <= 0)
    print(f"  {bad.size:,} of {man.n_samples.size:,} rows have no length recorded")
    if bad.size == 0:
        print("  nothing to repair")
        return

    runs = list(man.runs)
    for code in np.unique(man.run_code[bad]):
        n = int((man.run_code[bad] == code).sum())
        total = int((man.run_code == code).sum())
        print(f"    run {runs[code]}: {n:,} of {total:,} rows affected")

    if args.dry_run:
        print("  dry run, stopping here")
        return

    lengths = true_lengths(man, bad)
    got = int((lengths > 0).sum())
    print(f"  recovered a length for {got:,} of {bad.size:,} rows")
    if got == 0:
        raise SystemExit("recovered nothing; not writing a manifest")

    # Keep int32, which is the manifest's schema; the longest read here is
    # well inside its range.
    man.n_samples = man.n_samples.astype(np.int32)
    man.n_samples[bad] = lengths.astype(np.int32)

    out = args.out or args.manifest
    if out == args.manifest:
        shutil.copyfile(args.manifest, args.manifest + ".bak")
        print(f"  kept a copy at {args.manifest}.bak")
    man.save(out)
    print(f"  wrote {out}")

    check = Manifest.load(out)
    still = int((check.n_samples <= 0).sum())
    print(f"  rows still without a length: {still:,}")
    v = check.n_samples[check.n_samples > 0]
    print(f"  lengths now: median {np.median(v):,.0f}  max {v.max():,}")


if __name__ == "__main__":
    main()
