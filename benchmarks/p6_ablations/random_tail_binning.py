"""Can we bin ONT's own barcodes when the sequence after them carries nothing?

Every other confound experiment in this project works on real reads, where the
sequence after the barcode is a real transcript and therefore correlates with
the barcode. The splice test grafts a real tail from another read, which makes
content point the wrong way but never removes it. The crop test cuts at our own
segmenter's boundary, which depends on the segmenter.

This builds the data instead of cutting it. Each simulated read is one of ONT's
barcodes followed by a tail, and the arms differ only in where the tail comes
from:

  random      a fresh random tail per read. Content carries zero barcode
              information by construction, so accuracy here is binning ability
              on the barcode alone.
  per_barcode a tail drawn once per barcode and reused for every read of it.
              Content identifies the barcode perfectly, which is the structure
              SCBC-96 has and the structure this paper argues inflates results.
  shared      one tail shared by every barcode. Content is uninformative, like
              `random`, but constant rather than varying, which separates "the
              tail tells you the barcode" from "the tail varies at all".

The gap between `random` and `per_barcode` is how much a confounded library
flatters a demultiplexer, measured rather than argued.

Reads are simulated with squigulator, so this measures barcode separability in
simulated signal. Sim-to-real transfer fails badly in this project (zero-shot
enrolment from simulation sits at chance), so nothing here should be read as a
prediction of real accuracy. Both arms share the simulator, so the comparison
between them is still meaningful even though neither is a real-world number.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BASES = "ACGT"


def read_fasta(path: str) -> dict[str, str]:
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]
            seqs[name] = ""
        elif name:
            seqs[name] += line.upper()
    return seqs


def random_seq(rng: np.random.Generator, n: int) -> str:
    return "".join(rng.choice(list(BASES), size=n))


def build_fasta(barcodes: dict[str, str], arm: str, reads_per_bc: int,
                tail_len: int, rng: np.random.Generator, out: Path) -> int:
    """Write one entry per simulated read, naming it squigulator style.

    `_barcode_from_read_id` in myriaplex.io reads the truth out of the second
    `!`-separated field, so the name has to carry the barcode there.
    """
    shared = random_seq(rng, tail_len) if arm == "shared" else None
    per_bc = ({b: random_seq(rng, tail_len) for b in barcodes}
              if arm == "per_barcode" else None)
    n = 0
    with open(out, "w") as fh:
        for bc, seq in barcodes.items():
            for i in range(reads_per_bc):
                if arm == "random":
                    tail = random_seq(rng, tail_len)
                elif arm == "per_barcode":
                    tail = per_bc[bc]
                else:
                    tail = shared
                # Squigulator wraps the contig name into the read id as
                # `S1_N!<contig>!start!end!strand`, so the contig name must be
                # the label plus something unique. The `_r<i>` suffix is
                # stripped again when the manifest is relabelled.
                fh.write(f">{bc}_r{i}\n{seq}{tail}\n")
                n += 1
    return n


def simulate(squigulator: str, fasta: Path, out_slow5: Path, profile: str,
             seed: int) -> None:
    cmd = [squigulator, "-x", profile, str(fasta), "-o", str(out_slow5),
           "--full-contigs", "--seed", str(seed),
                        # One thread, deliberately. squigulator with -t 4
                        # produces different signal on every run despite
                        # --seed: same sequences, different noise. Measured
                        # here, 18,090 of 23,964 reads differed between two
                        # runs of identical arguments. Single threaded it is
                        # bit-reproducible, which is what a recorded seed has
                        # to mean.
                        "-t", "1"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=7200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--barcodes", required=True, help="fasta of barcode sequences")
    ap.add_argument("--arms", default="random,per_barcode,shared")
    ap.add_argument("--n-barcodes", type=int, default=24)
    ap.add_argument("--reads-per-barcode", type=int, default=400)
    ap.add_argument("--tail-len", type=int, default=600,
                    help="bases after the barcode. 600 comfortably exceeds the "
                         "window at RNA002's 43 samples per base.")
    ap.add_argument("--profile", default="rna-r9-min",
                    help="rna-r9-min matches RNA002, which is what the real "
                         "reads in this project are")
    ap.add_argument("--squigulator", default="~/tools/squigulator/squigulator")
    ap.add_argument("--work", default="/tmp/random_tail")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="results/random_tail_binning.json")
    args = ap.parse_args()

    squig = Path(args.squigulator).expanduser()
    if not squig.exists():
        raise SystemExit(f"no squigulator at {squig}")
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    all_bc = read_fasta(args.barcodes)
    names = sorted(all_bc)[: args.n_barcodes]
    barcodes = {n: all_bc[n] for n in names}
    print(f"  {len(barcodes)} barcodes, {len(next(iter(barcodes.values())))} bases each")
    print(f"  {args.reads_per_barcode} reads each, tail {args.tail_len} bases, "
          f"profile {args.profile}")

    results = []
    for arm in args.arms.split(","):
        rng = np.random.default_rng(args.seed * 977 + hash(arm) % 1000)
        fa = work / f"{arm}_seed{args.seed}.fa"
        s5 = work / f"{arm}_seed{args.seed}.slow5"
        n = build_fasta(barcodes, arm, args.reads_per_barcode, args.tail_len,
                        rng, fa)
        print(f"\n=== arm {arm}: {n:,} reads ===", flush=True)
        if not s5.exists():
            simulate(str(squig), fa, s5, args.profile, args.seed)
        print(f"  simulated -> {s5} ({s5.stat().st_size/1e6:.0f} MB)", flush=True)
        results.append({"arm": arm, "n_reads": n, "slow5": str(s5),
                        "fasta": str(fa)})

    rec = {"experiment": "random_tail_binning",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "config": vars(args), "arms": results,
           "note": ("Simulated signal only. The comparison between arms is the "
                    "measurement; neither arm predicts real accuracy, because "
                    "sim-to-real transfer fails badly in this project.")}
    Path(args.out).write_text(json.dumps(rec, indent=2, default=str),
                              encoding="utf-8")
    print(f"\n  wrote {args.out}")
    print("  next: scan each slow5 into a manifest and train, see "
          "scripts/run_random_tail.sh")


if __name__ == "__main__":
    main()
