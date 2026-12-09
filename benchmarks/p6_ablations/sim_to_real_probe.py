#!/usr/bin/env python3
"""Can a barcode be enrolled from synthesised signal instead of real reads?

This is the zero-shot path. Every barcode's DNA sequence is known, so its
signal can be simulated and used as the reference. A barcode with no reads at
all then becomes a barcode with a reference, which is the one route to
enrolment that cannot fail for lack of examples.

The probe asks one question: does the embedding of a simulated barcode land
near the real reads of that same barcode, and nearer to them than to any other
barcode's reads? Three numbers answer it.

  rank of the true barcode when the simulated read is used as the query
  cosine to the true barcode's real centroid, against the best wrong one
  retrieval accuracy with an index built entirely from simulated references

The domain gap is the whole risk. Squigulator's own documentation calls its
RNA004 parameters crude, and it gives RNA004 zero dwell deviation while real
dwell varies, so a large gap here would be unsurprising and is exactly what
needs measuring rather than assuming.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.index import ReferenceIndex, l2_normalise  # noqa: E402
from myriaplex.io import Manifest, scan_slow5  # noqa: E402
from myriaplex.model import build_encoder  # noqa: E402
from myriaplex.preprocess import prepare  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def read_fasta(path: str) -> dict[str, str]:
    seqs, name, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            elif line:
                buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def simulate(squigulator: str, fasta: str, out_slow5: str, profile: str,
             n_per_seq: int, seed: int) -> None:
    """Simulate signal for every sequence in the fasta.

    --full-contigs is required, not preferred: squigulator spins forever in an
    unbounded retry loop on references shorter than 200 bases when sampling
    reads, and barcodes are shorter than that.
    """
    cmd = [squigulator, "-x", profile, fasta, "-o", out_slow5,
           "--full-contigs", "--seed", str(seed),
                        # One thread, deliberately. squigulator with -t 4
                        # produces different signal on every run despite
                        # --seed: same sequences, different noise. Measured
                        # here, 18,090 of 23,964 reads differed between two
                        # runs of identical arguments. Single threaded it is
                        # bit-reproducible, which is what a recorded seed has
                        # to mean.
                        "-t", "1"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=1800)


@torch.no_grad()
def embed_slow5(path: str, encoder, window: int, skip: int,
                device: torch.device, batch: int = 64):
    """Embed every read of a simulated slow5, keeping its reference name."""
    from myriaplex.io import SignalReader

    rep = scan_slow5(path)
    rows = rep["rows"]
    man = Manifest(files=[path], formats=["slow5"], barcodes=[], runs=["sim"],
                   labs=["sim"])
    n = len(rows["read_id"])
    man.read_id = np.array(rows["read_id"], dtype="S48")
    man.file_idx = np.zeros(n, dtype=np.int32)
    man.locator = np.array(rows["locator"], dtype=np.int64)
    man.barcode_code = np.full(n, -1, dtype=np.int32)
    man.run_code = np.zeros(n, dtype=np.int16)
    man.lab_code = np.zeros(n, dtype=np.int8)
    man.chem_code = np.zeros(n, dtype=np.int8)
    man.n_samples = np.array(rows["n_samples"], dtype=np.int32)

    reader = SignalReader(man)
    names = [(r.split("!")[1] if "!" in r else r) for r in rows["read_id"]]

    embs = []
    for i in range(0, n, batch):
        chunk = []
        for j in range(i, min(i + batch, n)):
            raw = reader.read(j, window + skip)
            sig, msk = prepare(raw, window=window, skip=skip)
            chunk.append((sig, msk))
        sig = torch.from_numpy(np.stack([c[0] for c in chunk])).unsqueeze(1).to(device)
        msk = torch.from_numpy(np.stack([c[1] for c in chunk])).to(device)
        embs.append(encoder(sig, msk).float().cpu().numpy())
    return np.concatenate(embs), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--embeddings", required=True,
                    help="real-read embeddings from the matching training run")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fasta", required=True, help="barcode sequences")
    ap.add_argument("--squigulator", default=os.path.expanduser("~/tools/squigulator/squigulator"))
    ap.add_argument("--profile", default="rna004-min",
                    help="rna004-min for RNA004, rna-r9-min for RNA002")
    ap.add_argument("--split", default="test", help="which real split to compare against")
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--max-barcodes", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    encoder = build_encoder(ck["model_cfg"]).to(device)
    encoder.load_state_dict(ck["encoder"])
    encoder.eval()

    man = Manifest.load(args.manifest)
    z = np.load(args.embeddings, allow_pickle=True)
    real_e = z[f"{args.split}_embeddings"]
    real_y = np.array([man.barcodes[c] for c in z[f"{args.split}_labels"]],
                      dtype=object)
    present = sorted(set(real_y.tolist()))
    print(f"real reads: {real_e.shape[0]} across {len(present)} barcodes")

    seqs = read_fasta(args.fasta)
    usable = [b for b in present if b in seqs]
    print(f"barcode sequences available for {len(usable)} of {len(present)}")
    if not usable:
        sys.exit("no barcode in the real data has a sequence in the fasta, so "
                 "nothing can be simulated. This probe needs both.")
    usable = usable[: args.max_barcodes]

    with tempfile.TemporaryDirectory() as tmp:
        fa = os.path.join(tmp, "subset.fa")
        with open(fa, "w") as fh:
            for b in usable:
                fh.write(f">{b}\n{seqs[b]}\n")
        s5 = os.path.join(tmp, "sim.slow5")
        print(f"simulating {len(usable)} barcodes with profile {args.profile}",
              flush=True)
        simulate(args.squigulator, fa, s5, args.profile, 1, args.seed)
        sim_e, sim_names = embed_slow5(s5, encoder, args.window, args.skip, device)
    print(f"simulated embeddings: {sim_e.shape}")

    # Real centroid per barcode, the thing a simulated reference has to match.
    cents, cent_names = [], []
    for b in usable:
        m = real_y == b
        if m.sum() >= 5:
            cents.append(l2_normalise(l2_normalise(real_e[m]).mean(0)))
            cent_names.append(b)
    cents = np.stack(cents)
    print(f"real centroids: {cents.shape[0]}")

    sim_by_name = {}
    for e, n in zip(sim_e, sim_names):
        sim_by_name.setdefault(n, []).append(e)

    ranks, cos_true, cos_best_wrong = [], [], []
    for i, b in enumerate(cent_names):
        if b not in sim_by_name:
            continue
        q = l2_normalise(np.mean(sim_by_name[b], axis=0))
        sims = cents @ q
        order = np.argsort(-sims)
        ranks.append(int(np.flatnonzero(order == i)[0]) + 1)
        cos_true.append(float(sims[i]))
        wrong = np.delete(sims, i)
        cos_best_wrong.append(float(wrong.max()))

    ranks = np.array(ranks)
    n = len(cent_names)
    print(f"\nsimulated reference against real centroids, {len(ranks)} barcodes:")
    print(f"  top-1     {float((ranks == 1).mean()):.4f}   (chance {1 / n:.4f})")
    print(f"  top-5     {float((ranks <= 5).mean()):.4f}")
    print(f"  median rank {int(np.median(ranks))} of {n}")
    print(f"  cosine to true centroid   {np.mean(cos_true):+.4f}")
    print(f"  cosine to best wrong one  {np.mean(cos_best_wrong):+.4f}")
    print(f"  margin                    {np.mean(cos_true) - np.mean(cos_best_wrong):+.4f}")

    # The end-to-end version: index built only from simulated signal, queried
    # with real reads. This is what zero-shot enrolment would actually do.
    idx = ReferenceIndex(sim_e.shape[1])
    for b in cent_names:
        if b in sim_by_name:
            idx.enrol(b, np.stack(sim_by_name[b]))
    keep = np.isin(real_y, list(idx.names))
    names, scores, _ = idx.assign(real_e[keep], threshold=-1.0)
    acc = float((names == real_y[keep]).mean())
    print(f"\nindex built only from simulated references, queried with "
          f"{int(keep.sum())} real reads:")
    print(f"  accuracy {acc:.4f}   (chance {1 / len(idx):.4f})")

    rec = {
        "experiment": "sim_to_real_probe",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": os.path.basename(args.checkpoint),
        "profile": args.profile,
        "n_barcodes": n,
        "top1": round(float((ranks == 1).mean()), 5),
        "top5": round(float((ranks <= 5).mean()), 5),
        "median_rank": int(np.median(ranks)),
        "chance": round(1 / n, 5),
        "cosine_true": round(float(np.mean(cos_true)), 5),
        "cosine_best_wrong": round(float(np.mean(cos_best_wrong)), 5),
        "zero_shot_accuracy": round(acc, 5),
        "caveat": ("Squigulator calls its RNA004 parameters crude and gives "
                   "RNA004 zero dwell deviation while real dwell varies. A "
                   "poor result here indicts the simulator as much as the "
                   "encoder."),
    }
    dst = os.path.join(ROOT, "results",
                       f"sim_to_real_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
                       f"{'_' + args.tag if args.tag else ''}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
