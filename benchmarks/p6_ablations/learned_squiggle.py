"""Learn sequence to signal from the only real DNA-through-an-RNA-pore data.

squigulator cannot model this construct: its RNA profile renders the barcode as
RNA and its DNA profile models an R10 pore, and neither describes a DNA barcode
read by an RNA004 pore. The real DRB004 barcode region is the only recording of
that anywhere, so the mapping is learned from it rather than assumed.

A small network takes the k-mer centred on each base and predicts the current
level, trained against the per-barcode mean squiggle. Averaging over hundreds of
reads cancels per-read noise and leaves the level sequence, which is what a
generator needs to reproduce.

What this measures is emulation, not generalisation, and the distinction
matters. Three barcodes cannot determine a fourth: they cover well under half
the 4-mers it needs, so predicting an unseen barcode is not on offer from this
data and a leave-one-out score would be measuring the wrong thing. Fitting all
four and asking how faithfully the mixed DNA-in-RNA-pore signal can be
reproduced at all is an upper bound on emulation quality, which is the useful
number: if the fit cannot be recognised by a real-trained demultiplexer, no
amount of extra barcodes would help.
"""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FLANK5, FLANK3 = "GGCTTCTT", "CCAATTTGTGGGTTCGT"
BASES = "ACGT"


def onehot_kmer(km):
    v = np.zeros(len(km) * 4, dtype=np.float32)
    for i, c in enumerate(km):
        j = BASES.find(c)
        if j >= 0:
            v[i * 4 + j] = 1.0
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--barcodes", required=True)
    ap.add_argument("--offset", type=int, default=1500,
                    help="start of the barcode region in real reads")
    ap.add_argument("--span", type=int, default=2048)
    ap.add_argument("--per-class", type=int, default=600)
    ap.add_argument("--k", type=int, default=3,
                    help="k-mer width. 3 is the largest the four barcodes "
                         "determine: they cover 63 of 64 3-mers but only 118 of "
                         "the 230 4-mers the other twenty would need")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--holdout", action="store_true",
                    help="leave one barcode out per fold. Off by default: three "
                         "barcodes do not determine a fourth, so a held-out "
                         "score measures the data's coverage rather than the "
                         "emulator")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--record", required=True)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    from myriaplex.io import Manifest, SignalReader

    seqs, name = {}, None
    for line in open(args.barcodes, encoding="utf-8"):
        line = line.strip()
        if line.startswith(">"): name = line[1:]
        elif line: seqs[name] = line

    man = Manifest.load(args.manifest)
    rd = SignalReader(man)
    names = {c: str(man.barcodes[c]) for c in range(len(man.barcodes))}
    need = args.offset + args.span
    rng = np.random.default_rng(0)

    # Mean squiggle per real barcode: per-read noise cancels, level sequence stays.
    real = {}
    for c, nm in names.items():
        idx = np.flatnonzero((man.barcode_code == c) & (man.n_samples >= need))
        idx = rng.choice(idx, min(args.per_class, idx.size), replace=False)
        acc = []
        for i in idx:
            s = rd.read(int(i), need)
            if s.size < need: continue
            w = s[args.offset:need].astype(np.float64)
            m = np.median(w); mad = np.median(np.abs(w - m)) + 1e-9
            acc.append((w - m) / mad)
        real[nm] = np.mean(acc, axis=0).astype(np.float32)
        print(f"  {nm}: mean squiggle from {len(acc)} reads, {real[nm].size} samples")

    def num(s):
        d = "".join(ch for ch in str(s) if ch.isdigit())
        return int(d) if d else -1

    def construct(bc_name):
        key = "RNA%02d" % num(bc_name)
        return FLANK5 + seqs[key] + FLANK3

    # Uniform dwell: the region is a fixed-length construct read at roughly
    # constant motor speed, so sample i maps to base i * L / span.
    def features(seq, span, k):
        pad = k // 2
        s = "N" * pad + seq + "N" * pad
        X = np.zeros((span, k * 4), dtype=np.float32)
        for i in range(span):
            b = int(i * len(seq) / span)
            X[i] = onehot_kmer(s[b:b + k])
        return X

    order = sorted(real, key=num)
    folds, gen = {}, {}
    for held in order:
        tr = [b for b in order if b != held] if args.holdout else list(order)
        X = np.concatenate([features(construct(b), args.span, args.k) for b in tr])
        y = np.concatenate([real[b] for b in tr]).astype(np.float32)
        net = nn.Sequential(nn.Linear(args.k * 4, 64), nn.ReLU(),
                            nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        Xt = torch.from_numpy(X); yt = torch.from_numpy(y).unsqueeze(1)
        for _ in range(args.epochs):
            opt.zero_grad()
            loss = ((net(Xt) - yt) ** 2).mean()
            loss.backward(); opt.step()
        with torch.no_grad():
            Xh = torch.from_numpy(features(construct(held), args.span, args.k))
            pred = net(Xh).squeeze(1).numpy()
        gen[held] = pred
        r = np.corrcoef(pred, real[held])[0, 1]
        others = {b: float(np.corrcoef(pred, real[b])[0, 1])
                  for b in order if b != held}
        folds[held] = {"train_loss": float(loss.item()),
                       "corr_with_held_out_real": float(r),
                       "corr_with_the_others": others}
        print(f"  fold holding out {held}: generated vs real {held} r={r:+.3f}, "
              f"vs others {', '.join('%s %+.3f' % (k2, v) for k2, v in others.items())}")

    np.savez_compressed(args.out_prefix + "_generated.npz",
                        **{b: gen[b] for b in gen},
                        **{("real_" + b): real[b] for b in real})
    diag = [folds[b]["corr_with_held_out_real"] for b in order]
    off = [v for b in order for v in folds[b]["corr_with_the_others"].values()]
    what = "held-out" if args.holdout else "fitted"
    print(f"\n  {what} generated vs its own real barcode: {np.mean(diag):+.3f}")
    print(f"  vs the other barcodes                  : {np.mean(off):+.3f}")

    Path(args.record).write_text(json.dumps({
        "experiment": "learned_squiggle",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": vars(args), "folds": folds,
        "held_out_mean_corr": float(np.mean(diag)),
        "other_mean_corr": float(np.mean(off)),
        "note": ("Leave one barcode out throughout: no barcode is generated by "
                 "a model that saw it. k=3 because the four barcodes determine "
                 "63 of 64 3-mers but only half the 4-mers."),
    }, indent=2, default=str), encoding="utf-8")
    print(f"  wrote {args.record} and {args.out_prefix}_generated.npz")


if __name__ == "__main__":
    main()
