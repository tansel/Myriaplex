#!/usr/bin/env python3
"""How far can real reads drift from a simulated reference before zero-shot breaks?

The ceiling test showed that enrolling from synthesised signal works perfectly
when the reference and the query come from the same generator. That is close to
a tautology, because squigulator gives RNA004 zero dwell deviation, so the
reference is nearly a copy of the query.

Real reads are not copies. Dwell varies read to read, amplitude drifts, and the
pore is noisy. This sweep builds that gap on purpose: references stay clean, as
a zero-shot index would be, while queries are simulated with increasing dwell
deviation and amplitude noise, standing in for real reads. The curve says how
much mismatch the embedding tolerates.

It is still simulation on both sides, so it measures sensitivity to a
controlled perturbation rather than the true sim-to-real gap. What it can do is
rule the approach out cheaply: if accuracy collapses at a dwell deviation well
below what real data shows, zero-shot will not survive real reads either.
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

from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.model import build_encoder  # noqa: E402

from sim_to_real_probe import embed_slow5, read_fasta  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def simulate(squig, fasta, out, profile, seed, dwell_std=None, amp_noise=None,
             n_repeat=1):
    cmd = [squig, "-x", profile, fasta, "-o", out, "--full-contigs",
           "--seed", str(seed),
           # -t 1 because squigulator's noise generation is not reproducible
           # across threads even with --seed. See synthetic_tail_splice.py.
           "-t", "1"]
    if dwell_std is not None:
        cmd += ["--dwell-std", str(dwell_std)]
    if amp_noise is not None:
        cmd += ["--amp-noise", str(amp_noise)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=3600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--squigulator", default=os.path.expanduser("~/tools/squigulator/squigulator"))
    ap.add_argument("--profile", default="rna004-min")
    ap.add_argument("--n-barcodes", type=int, default=200)
    ap.add_argument("--dwell-stds", default="0,1,2,4,8,16,31")
    ap.add_argument("--amp-noise", type=float, default=1.0)
    ap.add_argument("--window", type=int, default=5952)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "domain_gap_sweep.json"))
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    enc = build_encoder(ck["model_cfg"]).to(device)
    enc.load_state_dict(ck["encoder"])
    enc.eval()

    seqs = read_fasta(args.fasta)
    names = sorted(seqs)[: args.n_barcodes]
    print(f"{len(names)} barcodes, profile {args.profile}, "
          f"dwell mean 31 samples per base is the RNA004 default")

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        fa = os.path.join(tmp, "bc.fa")
        with open(fa, "w") as fh:
            for n in names:
                fh.write(f">{n}\n{seqs[n]}\n")

        # References: clean, exactly what a zero-shot index would hold.
        ref5 = os.path.join(tmp, "ref.slow5")
        simulate(args.squigulator, fa, ref5, args.profile, args.seed)
        ref_e, ref_n = embed_slow5(ref5, enc, args.window, args.skip, device)
        idx = ReferenceIndex(ref_e.shape[1])
        for e, n in zip(ref_e, ref_n):
            idx.enrol(n, e[None, :])
        print(f"reference index: {len(idx)} barcodes\n")

        print(f"  {'dwell std':>10} {'accuracy':>9} {'cos true':>9} {'cos wrong':>10}")
        for ds in [float(x) for x in args.dwell_stds.split(",")]:
            q5 = os.path.join(tmp, f"q{ds}.slow5")
            simulate(args.squigulator, fa, q5, args.profile, args.seed + 1,
                     dwell_std=ds, amp_noise=args.amp_noise)
            q_e, q_n = embed_slow5(q5, enc, args.window, args.skip, device)
            pred, scores, _ = idx.assign(q_e, threshold=-1.0)
            truth = np.array(q_n, dtype=object)
            acc = float((pred == truth).mean())

            # Cosine to the right reference against the best wrong one, which
            # says whether errors are near-misses or the space collapsing.
            sims = idx.search(q_e, top_k=len(idx))[0]
            order_names = None
            cos_true, cos_wrong = [], []
            mat = idx.matrix
            name_to_row = {n: i for i, n in enumerate(idx.names)}
            qn = np.stack([q_e[i] / max(np.linalg.norm(q_e[i]), 1e-9)
                           for i in range(len(q_e))])
            full = qn @ mat.T
            for i, t in enumerate(truth):
                j = name_to_row.get(t)
                if j is None:
                    continue
                cos_true.append(float(full[i, j]))
                cos_wrong.append(float(np.delete(full[i], j).max()))

            rows.append({"dwell_std": ds, "accuracy": round(acc, 5),
                         "cos_true": round(float(np.mean(cos_true)), 5),
                         "cos_best_wrong": round(float(np.mean(cos_wrong)), 5),
                         "n_queries": int(len(q_e))})
            print(f"  {ds:>10.1f} {acc:>9.4f} {np.mean(cos_true):>9.4f} "
                  f"{np.mean(cos_wrong):>10.4f}")

    rec = {
        "experiment": "domain_gap_sweep",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": os.path.basename(args.checkpoint),
        "profile": args.profile,
        "n_barcodes": len(names),
        "chance": round(1 / len(names), 5),
        "amp_noise": args.amp_noise,
        "note": ("References are simulated clean, as a zero-shot index would "
                 "be. Queries are simulated with rising dwell deviation to "
                 "stand in for real reads. Both sides are simulation, so this "
                 "bounds the approach rather than measuring the real gap. The "
                 "encoder was trained on dwell deviation 0 signal."),
        "sweep": rows,
    }
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"\nchance is {1 / len(names):.4f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
