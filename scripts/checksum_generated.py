"""Record a checksum per generated array so kept data can be proven intact.

The generated chimeric signal cannot currently be regenerated. squigulator with
`-t 4` produces different noise on every run despite `--seed`: in a direct test,
18,090 of 23,964 reads differed between two runs of identical arguments, while
the sequences, cut points and read ids were bit-identical. The simulator is
reproducible only single threaded, which every generator in this repository now
uses, but the data already on disk was made with four threads and is therefore
unique.

So the arrays are kept rather than reduced to a recipe, and this writes the
checksums that let a later reader prove the files are the ones the paper used.
Once data has been regenerated single threaded, a recipe alone would suffice and
the arrays could be dropped; until then they cannot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", default="results/generated_data_checksums.json")
    args = ap.parse_args()

    entries = []
    for d in args.dirs:
        for f in sorted(Path(d).rglob("*.npz")):
            z = np.load(f)
            entries.append({
                "path": str(f),
                "bytes": f.stat().st_size,
                "sha256": sha256_of(f),
                "n_reads": int(z["signal"].shape[0]) if "signal" in z else None,
                "arrays": sorted(z.files),
                "signal_sha256": (
                    hashlib.sha256(z["signal"].tobytes()).hexdigest()
                    if "signal" in z else None),
            })
            print(f"  {f}  {entries[-1]['bytes']/1e6:.0f} MB  "
                  f"{entries[-1]['sha256'][:16]}", flush=True)

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         text=True).strip()
    except Exception:
        commit = "not a git repo"
    rec = {
        "experiment": "generated_data_checksums",
        "commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_files": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
        "note": ("These arrays cannot be regenerated: they were simulated with "
                 "squigulator -t 4, whose noise is not reproducible across runs "
                 "even with --seed. Every generator now passes -t 1, which is "
                 "bit-reproducible, so data made from here on can be described "
                 "by a recipe instead. These files cannot."),
    }
    Path(args.out).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"\n  {len(entries)} files, {rec['total_bytes']/1e9:.1f} GB")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
