"""Build barcoded direct RNA signal by splicing a DNA barcode into an RNA body.

Rendering the whole construct with one profile puts the barcode in the wrong
chemistry: Oxford Nanopore's direct RNA barcode is DNA in the reverse
transcription adapter, and squigulator applies one profile per construct. That
produced simulated barcodes that separate perfectly among themselves and match
nothing the instrument reads.

Here the two regions are simulated separately, the barcode with a DNA profile
and the body with rna004, and joined. Three corrections are applied at the join
because the profiles differ in more than base chemistry:

  dwell    DNA at 400 bases per second against RNA004's roughly 130 gives about
           a third of the samples per base, so the barcode segment is resampled
           to the host's samples-per-base before splicing.
  level    the two profiles sit at different current ranges, so the segment is
           rescaled to the host read's own median and MAD, which is also what
           the model's normalisation would do to it.
  edges    a short cosine ramp across the join, so the encoder cannot key on a
           step discontinuity that no real molecule has.

This remains an approximation and the reason is worth stating: the real DNA
barcode is read by the RNA004 pore with the RNA motor, whereas a DNA profile
models an R10 pore at DNA speed. Neither profile describes DNA in an RNA pore.
Whether the approximation is close enough is decided by transfer to real reads,
not by how reasonable it sounds.
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

FLANK5 = "GGCTTCTT"
FLANK3 = "CCAATTTGTGGGTTCGT"


def resample(x: np.ndarray, factor: float) -> np.ndarray:
    """Stretch or compress in time by linear interpolation."""
    n_out = max(1, int(round(x.size * factor)))
    src = np.linspace(0.0, x.size - 1.0, n_out)
    return np.interp(src, np.arange(x.size), x).astype(np.float32)


def rescale(seg: np.ndarray, host: np.ndarray) -> np.ndarray:
    sm = np.median(seg); smad = np.median(np.abs(seg - sm)) + 1e-9
    hm = np.median(host); hmad = np.median(np.abs(host - hm)) + 1e-9
    return ((seg - sm) / smad * hmad + hm).astype(np.float32)


def ramp(a: np.ndarray, b: np.ndarray, n: int = 40) -> np.ndarray:
    """Cosine crossfade so the join is not a step the encoder can read."""
    n = min(n, a.size, b.size)
    if n < 2:
        return np.concatenate([a, b])
    w = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    mixed = a[-n:] * (1 - w) + b[:n] * w
    return np.concatenate([a[:-n], mixed.astype(np.float32), b[n:]])


def simulate(sq, fasta, out, profile, n, seed, extra=()):
    cmd = [sq, "-x", profile, fasta, "-o", out, "-t", "1", "--seed", str(seed),
           "--prefix=no", *extra]
    cmd += ["--full-contigs"] if n is None else ["-n", str(n)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"squigulator failed on {profile}:\n{p.stderr[-500:]}")


def read_blow5(path):
    import pyslow5
    f = pyslow5.Open(path, "r")
    out = {}
    for rec in f.seq_reads(pA=True):
        rid = str(rec["read_id"])
        name = rid.split("!")[1] if "!" in rid else rid
        out.setdefault(name, []).append(np.asarray(rec["signal"], dtype=np.float32))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--barcodes", required=True)
    ap.add_argument("--n-barcodes", type=int, default=24)
    ap.add_argument("--per-class", type=int, default=900)
    ap.add_argument("--body-len", type=int, default=1200)
    ap.add_argument("--dna-profile", default="dna-r10-prom")
    ap.add_argument("--rna-profile", default="rna004-prom")
    ap.add_argument("--squigulator", default="/home/tansel/tools/squigulator/squigulator")
    ap.add_argument("--work", default="/home/tansel/simbc/splice")
    ap.add_argument("--rna-dwell-std", type=float, default=35.0,
                    help="RNA004 dwell spread. The profile default is 0, which "
                         "makes every read identical in timing")
    ap.add_argument("--dna-dwell-std", type=float, default=19.0,
                    help="same 0.81 ratio applied to the DNA segment's own "
                         "dwell-mean of about 24 samples per base")
    ap.add_argument("--rna-bps", type=int, default=130,
                    help="translocation speed for the DNA profile, set to "
                         "RNA004's rate so the barcode is generated at the "
                         "speed the pore actually reads it")
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", required=True)
    args = ap.parse_args()

    work = Path(args.work); work.mkdir(parents=True, exist_ok=True)
    seqs, name = {}, None
    for line in open(args.barcodes, encoding="utf-8"):
        line = line.strip()
        if line.startswith(">"): name = line[1:]
        elif line: seqs[name] = line
    keep = sorted(seqs)[: args.n_barcodes]

    rng = np.random.default_rng(7)
    body = "".join(rng.choice(list("ACGT"), args.body_len))
    bc_len = len(FLANK5) + 36 + len(FLANK3)
    total_len = args.body_len + bc_len

    # Full constructs, not the barcode region alone. squigulator will not emit
    # reads from a 61 nt contig: an earlier attempt hung for an hour on a
    # zero-byte output. Simulating the whole construct under each profile and
    # taking the barcode samples from one and the body from the other avoids the
    # minimum length entirely, and because both hold the same sequence at the
    # same length the boundary sits at the same proportional position in each.
    fa = work / "constructs.fa"
    with fa.open("w") as fh:
        for k in keep:
            fh.write(f">{k}\n{body}{FLANK5}{seqs[k]}{FLANK3}\n")
    print(f"  {len(keep)} constructs of {total_len} nt, barcode region the "
          f"last {bc_len} nt, so first in the signal")

    sig_all, lab_all, run_all = [], [], []
    for run_i, seed in enumerate((1, 2)):
        n = args.per_class * len(keep)
        dna_out = str(work / f"dna_{seed}.blow5")
        rna_out = str(work / f"rna_{seed}.blow5")
        # --bps sets translocation speed independently of the profile, so the
        # DNA k-mer levels are generated at RNA004's rate natively instead of
        # being resampled afterwards.
        # dwell-std matters more than anything else here. squigulator's rna004
        # profile ships with dwell-std 0, so every simulated read has identical
        # timing; the docs say that maximises basecalling accuracy, which is the
        # right default for testing basecallers and the wrong one for realism.
        # ONT published a std for R9 RNA but not RNA004, dwell-mean 43 with
        # dwell-std 35, a ratio of 0.81. At 35 the simulated level separation is
        # 0.3969 against real DRB004's 0.3945, closing a 37% gap that no amount
        # of amplitude augmentation could touch.
        simulate(args.squigulator, str(fa), dna_out, args.dna_profile, n, seed,
                 extra=("--bps", str(args.rna_bps),
                        "--dwell-std", str(args.dna_dwell_std)))
        simulate(args.squigulator, str(fa), rna_out, args.rna_profile, n, seed,
                 extra=("--dwell-std", str(args.rna_dwell_std)))
        dna = read_blow5(dna_out)
        rna = read_blow5(rna_out)
        print(f"  run {seed}: {sum(len(v) for v in dna.values()):,} DNA reads, "
              f"{sum(len(v) for v in rna.values()):,} RNA reads")

        for ci, k in enumerate(keep):
            dpool, rpool = dna.get(k, []), rna.get(k, [])
            if not dpool or not rpool:
                sys.exit(f"missing simulated reads for {k}")
            for j in range(args.per_class):
                d = dpool[j % len(dpool)]
                r_ = rpool[j % len(rpool)]
                nb_d = max(1, int(round(d.size * bc_len / total_len)))
                nb_r = max(1, int(round(r_.size * bc_len / total_len)))
                seg = resample(d[:nb_d], nb_r / nb_d)
                seg = rescale(seg, r_[nb_r:])
                full = ramp(seg, r_[nb_r:])
                if full.size < args.window:
                    full = np.pad(full, (0, args.window - full.size))
                sig_all.append(full[: args.window])
                lab_all.append(ci)
                run_all.append(run_i)

    sig = np.stack(sig_all).astype(np.float32)
    lab = np.array(lab_all, dtype=np.int32)
    run = np.array(run_all, dtype=np.int16)
    np.savez_compressed(args.out, signal=sig, label=lab, run=run)
    print(f"  wrote {args.out}: {sig.shape[0]:,} reads x {sig.shape[1]:,} samples, "
          f"{len(keep)} barcodes, 2 runs")

    Path(args.record).write_text(json.dumps({
        "experiment": "splice_dna_barcode",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": vars(args), "n_reads": int(sig.shape[0]),
        "n_barcodes": len(keep),
        "note": ("Barcode simulated with a DNA profile and body with rna004, "
                 "joined after resampling to the host's samples per base, "
                 "rescaling to its median and MAD, and a 40 sample cosine ramp "
                 "across the join. Still an approximation: the real DNA barcode "
                 "is read by the RNA004 pore with the RNA motor, which no "
                 "available profile describes."),
    }, indent=2, default=str), encoding="utf-8")
    print(f"  wrote {args.record}")


if __name__ == "__main__":
    main()
