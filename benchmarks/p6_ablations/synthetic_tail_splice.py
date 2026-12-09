"""Real barcode signal, synthetic tail: binning with content removed by design.

An earlier version of this experiment simulated the whole construct, barcode
and tail together, with squigulator's RNA profile. That is wrong. ONT's direct
RNA barcodes sit in the reverse transcription adapter, which is DNA ligated to
an RNA transcript, so the pore sees DNA through the barcode and RNA after it.
No single squigulator profile produces that, and a fully simulated read would
have a barcode signal the instrument never generates.

So the read is built as a chimera instead. The barcode region is kept exactly as
the instrument recorded it, and only the part after the boundary is replaced
with simulated signal from a freshly drawn random sequence. The barcode stays
real; the tail stops carrying any information about which barcode it follows.

Arms, differing only in what the replacement tail encodes:

  intact       untouched real reads. The reference.
  synth_random a fresh random sequence per read. Content carries nothing, so
               accuracy here is binning on the barcode alone.
  synth_fixed  one random sequence per barcode, reused for all its reads.
               Content identifies the barcode perfectly, which is the structure
               SCBC-96 has. The gap to synth_random is what a confounded
               library is worth.

synth_random and synth_fixed share the same splice, the same join artefact and
the same simulator, so the difference between them isolates content. Comparing
either against intact also carries the join artefact, which the splice test
measured separately at roughly nine points.

The simulated tail is rescaled to the host read's own median and MAD before
splicing, so the join is not a step change in amplitude that the encoder could
detect instead of the thing we are asking about.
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


def random_seq(rng: np.random.Generator, n: int) -> str:
    return "".join(rng.choice(list(BASES), size=n))


def simulate_tails(squig: str, seqs: dict[str, str], profile: str, seed: int,
                   work: Path) -> dict[str, np.ndarray]:
    """Simulate one signal per named sequence and return them by name."""
    fa = work / f"tails_{seed}.fa"
    s5 = work / f"tails_{seed}.slow5"
    with open(fa, "w") as fh:
        for name, s in seqs.items():
            fh.write(f">{name}\n{s}\n")
    if not s5.exists():
        subprocess.run([squig, "-x", profile, str(fa), "-o", str(s5),
                        "--full-contigs", "--seed", str(seed),
                        # One thread, deliberately. squigulator with -t 4
                        # produces different signal on every run despite
                        # --seed: same sequences, different noise. Measured
                        # here, 18,090 of 23,964 reads differed between two
                        # runs of identical arguments. Single threaded it is
                        # bit-reproducible, which is what a recorded seed has
                        # to mean.
                        "-t", "1"],
                       check=True, capture_output=True, timeout=7200)
    out: dict[str, np.ndarray] = {}
    with open(s5) as fh:
        for line in fh:
            if line.startswith(("#", "@")):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 8:
                continue
            rid = p[0]
            # squigulator writes S1_N!<contig>!start!end!strand
            parts = rid.split("!")
            name = parts[1] if len(parts) > 1 else rid
            try:
                sig = np.array(p[7].split(","), dtype=np.float32)
            except Exception:
                continue
            if sig.size:
                out[name] = sig
    return out


def rescale(tail: np.ndarray, host: np.ndarray) -> np.ndarray:
    """Put the simulated tail on the host read's own scale.

    Without this the join is a step in amplitude, which the encoder could learn
    instead of anything about the barcode.
    """
    hm = np.median(host)
    hs = np.median(np.abs(host - hm)) or 1.0
    tm = np.median(tail)
    ts = np.median(np.abs(tail - tm)) or 1.0
    return ((tail - tm) / ts * hs + hm).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--boundaries", default=None,
                    help="TSV of read_id, barcode, ts, pa1, pa2 from Dorado. "
                         "When given, ts is the splice point and no segmenter "
                         "is involved. Otherwise our segmenter places it.")
    ap.add_argument("--arms", default="intact,synth_random,synth_fixed")
    ap.add_argument("--max-reads", type=int, default=20000)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--tail-bases", type=int, default=400)
    ap.add_argument("--profile", default="rna-r9-min")
    ap.add_argument("--squigulator", default="~/tools/squigulator/squigulator")
    ap.add_argument("--work", default="data/synth_tail",
                    help="written here and kept, not a scratch "
                         "directory: the generated signal is part "
                         "of the record")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from myriaplex.io import Manifest, SignalReader

    squig = str(Path(args.squigulator).expanduser())
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    man = Manifest.load(args.manifest)
    reader = SignalReader(man)

    rows = np.flatnonzero(man.barcode_code >= 0)
    if rows.size > args.max_reads:
        rows = np.sort(rng.choice(rows, args.max_reads, replace=False))
    labels = man.barcode_code[rows]
    n_bc = len(set(labels.tolist()))
    print(f"  {rows.size:,} reads across {n_bc} barcodes")

    # Splice points.
    bounds = {}
    if args.boundaries:
        want = {rid: i for i, rid in enumerate(man.read_id)}
        with open(args.boundaries, encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) < 3:
                    continue
                i = want.get(p[0].encode())
                if i is None:
                    continue
                try:
                    ts = int(p[2])
                except ValueError:
                    continue
                if ts > 0:
                    bounds[i] = ts
        print(f"  {len(bounds):,} splice points from Dorado's ts tag")
    else:
        from myriaplex.segment import segment_adapter, BOUNDS
        for r in rows:
            sig = reader.read(int(r), 20000)
            seg = segment_adapter(sig, **BOUNDS["RNA002"])
            if seg:
                bounds[int(r)] = int(seg[1])
        print(f"  {len(bounds):,} splice points from our segmenter")

    usable = np.array([r for r in rows if int(r) in bounds])
    print(f"  {usable.size:,} reads have a splice point")

    # One simulated tail per distinct sequence needed.
    tails_per_barcode = {int(b): random_seq(rng, args.tail_bases)
                         for b in sorted(set(labels.tolist()))}

    records = {}
    for arm in args.arms.split(","):
        if arm == "intact":
            out = work / f"intact_seed{args.seed}.npz"
            sigs_i, labs_i, runs_i, rids_i = [], [], [], []
            for r in usable:
                host = reader.read(int(r), args.window * 3)
                if host.size < args.window:
                    continue
                pad = np.zeros(args.window * 3, dtype=np.float32)
                pad[:min(host.size, pad.size)] = host[:pad.size]
                sigs_i.append(pad)
                labs_i.append(int(man.barcode_code[r]))
                runs_i.append(int(man.run_code[r]))
                rids_i.append(man.read_id[r])
            arr_i = np.stack(sigs_i) if sigs_i else np.empty((0, 0), np.float32)
            np.savez_compressed(out, signal=arr_i,
                                label=np.array(labs_i, dtype=np.int32),
                                run=np.array(runs_i, dtype=np.int16),
                                read_id=np.array(rids_i))
            records[arm] = {"note": "unmodified reads",
                            "n_reads": int(arr_i.shape[0]), "path": str(out)}
            print(f"\n=== intact: {arr_i.shape[0]:,} reads -> {out} ===",
                  flush=True)
            continue
        if arm == "synth_fixed":
            seqs = {f"bc{b}": s for b, s in tails_per_barcode.items()}
        else:
            seqs = {f"r{i}": random_seq(rng, args.tail_bases)
                    for i in range(min(usable.size, 4000))}
        print(f"\n=== {arm}: simulating {len(seqs)} tails ===", flush=True)
        sigs = simulate_tails(squig, seqs, args.profile,
                              args.seed * 31 + len(arm), work)
        print(f"  got {len(sigs)} simulated tails", flush=True)
        records[arm] = {"n_tails": len(sigs)}

        out = work / f"{arm}_seed{args.seed}.npz"
        chimeras, keep_labels, keep_runs = [], [], []
        keep_rids, keep_keys, keep_cuts = [], [], []
        names = sorted(sigs)
        for k, r in enumerate(usable):
            host = reader.read(int(r), args.window * 3)
            cut = min(bounds[int(r)], host.size)
            if cut < 500 or cut >= host.size:
                continue
            if arm == "synth_fixed":
                key = f"bc{int(man.barcode_code[r])}"
            else:
                key = names[k % len(names)]
            t = sigs.get(key)
            if t is None or t.size < 100:
                continue
            need = args.window * 3 - cut
            reps = int(np.ceil(need / t.size))
            tail = np.tile(t, reps)[:need]
            chim = np.concatenate([host[:cut], rescale(tail, host[:cut])])
            chimeras.append(chim[: args.window * 3].astype(np.float32))
            keep_labels.append(int(man.barcode_code[r]))
            keep_runs.append(int(man.run_code[r]))
            keep_rids.append(man.read_id[r])
            keep_keys.append(key)
            keep_cuts.append(int(cut))
        arr = np.stack(chimeras) if chimeras else np.empty((0, 0), np.float32)
        # The recipe travels with the signal: given the manifest, these read
        # ids, these cut points and this tail sequence per row, the array can
        # be rebuilt exactly without rerunning the simulator.
        np.savez_compressed(out, signal=arr,
                            label=np.array(keep_labels, dtype=np.int32),
                            run=np.array(keep_runs, dtype=np.int16),
                            read_id=np.array(keep_rids),
                            tail_key=np.array(keep_keys),
                            cut=np.array(keep_cuts, dtype=np.int64),
                            tail_seq=np.array(
                                [seqs.get(k, "") for k in keep_keys]))
        records[arm]["n_reads"] = int(arr.shape[0])
        records[arm]["path"] = str(out)
        print(f"  wrote {arr.shape[0]:,} chimeric reads -> {out}", flush=True)

    rec = {"experiment": "synthetic_tail_splice",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "config": vars(args), "arms": records,
           "n_barcodes": n_bc,
           "note": ("Barcode signal is real and untouched; only the region "
                    "after the boundary is replaced with simulated signal, "
                    "rescaled to the host read's median and MAD. A fully "
                    "simulated read would be wrong because the barcode sits in "
                    "a DNA adapter and the tail is RNA, which no single "
                    "squigulator profile reproduces.")}
    Path(args.out).write_text(json.dumps(rec, indent=2, default=str),
                              encoding="utf-8")
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
