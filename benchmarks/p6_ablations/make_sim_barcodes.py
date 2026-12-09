"""Build simulated barcoded direct RNA constructs for a simulate-to-simulate test.

Zero-shot enrolment from simulated signal failed at chance against real reads
(0.0435 on 23 barcodes, exactly 1 in 23), and the draft says a
simulate-to-simulate control is the experiment that would apportion the blame
between the simulator and the encoder. This builds the data for it.

Two design choices matter.

Every barcode gets the SAME transcript body, so barcode identity and transcript
identity are independent by construction. That is the confound this paper spends
its length measuring, removed here for free because we are writing the molecules.
Any separation the encoder finds has to come from the barcode.

The two runs differ only in the simulator seed, which gives a cross-run split
that is honest for simulated data: no read from a run used in training appears
in test, exactly as splits.py enforces for real runs.

One caveat is not fixable here and is recorded rather than papered over. Oxford
Nanopore's direct RNA barcode sits in the reverse transcription adapter, which is
DNA co-sequenced with an RNA strand; RB-dRNAseq states this plainly and it is
why they moved the barcode to RNA. squigulator applies one profile to the whole
construct, so an rna004 profile simulates the barcode as RNA. The simulated
molecule is therefore not the molecule the instrument reads, which is the leading
candidate for why simulated references miss real ones entirely.
"""
from __future__ import annotations
import argparse
from pathlib import Path

# Flanks as given in ONT's chemistry technical document, written as DNA because
# that is what a simulator consumes.
FLANK5 = "GGCTTCTT"
FLANK3 = "CCAATTTGTGGGTTCGT"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--barcodes", required=True)
    ap.add_argument("--n", type=int, default=24, help="how many barcodes to use")
    ap.add_argument("--body-len", type=int, default=1200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7,
                    help="seed for the shared body only, not for the simulator")
    args = ap.parse_args()

    import numpy as np
    rng = np.random.default_rng(args.seed)
    body = "".join(rng.choice(list("ACGT"), args.body_len))

    seqs, name = {}, None
    for line in open(args.barcodes, encoding="utf-8"):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:]
        elif line:
            seqs[name] = line
    keep = sorted(seqs)[: args.n]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for k in keep:
            # Order matters and got this wrong once. Direct RNA is sequenced
            # 3' to 5', so a 5'-to-3' FASTA is read from its last base first.
            # With the barcode written first it landed at sample ~45,000 of a
            # 46,872 sample read, far outside any window, and the encoder
            # duly failed to separate the classes. Barcode last here means
            # barcode first in the signal, which is where the real adapter is.
            fh.write(f">{k}\n{body}{FLANK5}{seqs[k]}{FLANK3}\n")
    print(f"  wrote {len(keep)} constructs to {out}")
    print(f"  each is {len(FLANK5) + 36 + len(FLANK3) + args.body_len} nt, "
          f"body of {args.body_len} nt shared by every barcode")
    print(f"  barcodes: {keep[0]} to {keep[-1]}")


if __name__ == "__main__":
    main()
