"""Manifest for the simulated barcode runs, with the classes balanced.

squigulator's -n spreads reads over the contigs unevenly: a 4-barcode run of
8,000 asked for 2,000 each and returned 1,318, 2,654, 2,683 and 1,345, a
two-fold spread. Training on that would leave the arms differing in class
prior as well as in the variable under test, so every class is cut to the
smallest one and the count is recorded.

The barcode is read from the simulated read name, which squigulator writes as
`S1_7!RNA03!0!1261!+`, so the label comes from the construct the read was drawn
from rather than from anything we infer.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blow5", nargs="+", required=True,
                    help="one per run, in run order")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if len(args.blow5) != len(args.runs):
        sys.exit("need one run name per blow5 file")

    from myriaplex.io import build_manifest

    srcs = [{"path": p, "lab": "sim", "chemistry": "RNA004", "run_id": r}
            for p, r in zip(args.blow5, args.runs)]
    man, _ = build_manifest(srcs, verbose=False)
    print(f"  scanned {len(man):,} simulated reads")

    rid = [r.decode() if isinstance(r, bytes) else str(r) for r in man.read_id]
    labels = []
    for r in rid:
        parts = r.split("!")
        labels.append(parts[1] if len(parts) > 1 else "?")
    names = sorted({l for l in labels if l != "?"})
    code = {n: i for i, n in enumerate(names)}
    y = np.array([code.get(l, -1) for l in labels], dtype=np.int32)
    print(f"  {len(names)} barcodes: {names[0]} to {names[-1]}")

    rng = np.random.default_rng(args.seed)
    keep = []
    for r_i, r_name in enumerate(args.runs):
        in_run = man.run_code == r_i
        counts = {c: int(((y == c) & in_run).sum()) for c in range(len(names))}
        floor = min(counts.values())
        print(f"  {r_name}: per-class {min(counts.values())} to "
              f"{max(counts.values())}, cutting every class to {floor}")
        for c in range(len(names)):
            idx = np.flatnonzero((y == c) & in_run)
            keep.append(rng.choice(idx, floor, replace=False))
    keep = np.sort(np.concatenate(keep))

    man.barcode_code = y
    man.barcodes = np.array(names)
    sub = man.subset(keep) if hasattr(man, "subset") else None
    if sub is None:
        for attr in ("read_id", "file_idx", "locator", "barcode_code",
                     "run_code", "lab_code", "chem_code", "n_samples"):
            setattr(man, attr, getattr(man, attr)[keep])
        sub = man
    print(f"  kept {len(sub):,} reads, balanced across {len(names)} barcodes "
          f"and {len(args.runs)} runs")
    # blow5 sources come back with n_samples zero for every read, which reads
    # downstream as "unknown" rather than "short" and silently defeats any
    # length filter. Fill them here so the manifest is never handed on broken.
    if int((sub.n_samples <= 0).sum()):
        from myriaplex.io import SignalReader
        rd = SignalReader(sub)
        lens = np.zeros(len(sub.n_samples), dtype=np.int32)
        for i in range(len(lens)):
            lens[i] = rd.read(i, 1 << 30).size
        sub.n_samples = lens
        print(f"  filled n_samples for {len(lens):,} reads, median {int(np.median(lens)):,}")

    sub.save(args.out)
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
