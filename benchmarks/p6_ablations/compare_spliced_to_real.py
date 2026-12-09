"""Does the spliced DNA barcode resemble the real thing?

The real DRB004 barcode region is the only example anywhere of DNA passing
through an RNA flow cell, so it is the only reference that can judge whether a
simulated barcode is right. Profiles cannot settle it: squigulator's DNA profile
models an R10 pore and its RNA profile an RNA004 pore, and neither describes DNA
in an RNA004 pore.

Two questions, and only the second one matters.

  1. Do the simulated and real barcode regions look alike at all, in the coarse
     sense of level and noise statistics.
  2. Does simulated barcode k resemble REAL barcode k more than it resembles
     real barcodes j != k. This is the one that decides whether the simulation
     carries barcode identity, which is the entire point. The shared envelope is
     removed from both sides first, because the four real barcodes correlate
     0.74 to 0.95 with one another and that similarity would otherwise carry the
     comparison on its own.

Only four barcodes can be checked, since those are the only ones with real
signal. If the four fail there is no reason to trust the other twenty.
"""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def prof(x, bins=128):
    x = np.asarray(x, dtype=np.float64)
    m = np.median(x); mad = np.median(np.abs(x - m)) + 1e-9
    z = (x - m) / mad
    n = (z.size // bins) * bins
    return z[:n].reshape(bins, -1).mean(1) if n else None


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="spliced simulated arrays")
    ap.add_argument("--real-manifest", required=True)
    ap.add_argument("--real-offset", type=int, default=1500)
    ap.add_argument("--span", type=int, default=2048)
    ap.add_argument("--sim-span", type=int, default=2048)
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from myriaplex.io import Manifest, SignalReader

    z = np.load(args.npz)
    sig, lab = z["signal"], z["label"]
    sim = {}
    for c in sorted(set(lab.tolist()))[:4]:
        rows = np.flatnonzero(lab == c)[: args.per_class]
        ps = [prof(sig[r][: args.sim_span]) for r in rows]
        ps = [p for p in ps if p is not None]
        if ps:
            sim[c] = np.mean(ps, axis=0)

    man = Manifest.load(args.real_manifest)
    rd = SignalReader(man)
    need = args.real_offset + args.span
    rng = np.random.default_rng(0)
    real, rnames = {}, {}
    for c in sorted(set(man.barcode_code.tolist())):
        if c < 0: continue
        idx = np.flatnonzero((man.barcode_code == c) & (man.n_samples >= need))
        if idx.size == 0: continue
        idx = rng.choice(idx, min(args.per_class, idx.size), replace=False)
        ps = []
        for i in idx:
            s = rd.read(int(i), need)
            if s.size >= need:
                ps.append(prof(s[args.real_offset:need]))
        ps = [p for p in ps if p is not None]
        if ps:
            real[c] = np.mean(ps, axis=0)
            rnames[c] = str(man.barcodes[c])

    def num(s):
        d = "".join(ch for ch in str(s) if ch.isdigit())
        return int(d) if d else -1

    rkeys = sorted(real, key=lambda c: num(rnames[c]))
    skeys = sorted(sim)
    print("  real barcodes    :", [rnames[c] for c in rkeys])
    print("  simulated classes:", ["RNA%02d" % (c + 1) for c in skeys])

    rmean = np.mean([real[c] for c in rkeys], axis=0)
    smean = np.mean([sim[c] for c in skeys], axis=0)
    diag, off, table = [], [], {}
    print("\n  envelope removed, real (rows) against simulated (cols)")
    print("       " + "".join("%9s" % ("RNA%02d" % (c + 1)) for c in skeys))
    for rc in rkeys:
        row = []
        for sc in skeys:
            v = corr(real[rc] - rmean, sim[sc] - smean)
            row.append(v)
            (diag if num(rnames[rc]) == sc + 1 else off).append(v)
        table[rnames[rc]] = {("RNA%02d" % (c + 1)): round(v, 4)
                             for c, v in zip(skeys, row)}
        print("  %-5s%s" % (rnames[rc], "".join("%9.3f" % v for v in row)))

    dm, om = float(np.mean(diag)), float(np.mean(off))
    sd = float(np.std(off)) + 1e-9
    print("\n    diagonal %+.3f   off-diagonal %+.3f   difference %+.3f "
          "(%.1f sd of the off-diagonal spread)" % (dm, om, dm - om, (dm - om) / sd))
    verdict = ("the simulated barcodes carry identity that matches the real ones"
               if (dm - om) / sd > 2.0 else
               "no reliable correspondence: the simulation does not reproduce "
               "what distinguishes one real barcode from another")
    print("    %s" % verdict)

    Path(args.out).write_text(json.dumps({
        "experiment": "compare_spliced_to_real",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": vars(args), "matrix": table,
        "diagonal_mean": dm, "off_diagonal_mean": om,
        "difference": dm - om, "sd_units": (dm - om) / sd,
        "verdict": verdict,
        "note": ("Only four barcodes have real signal, so only four can be "
                 "checked. The real DRB004 barcode region is the only example "
                 "of DNA through an RNA flow cell available anywhere."),
    }, indent=2, default=str), encoding="utf-8")
    print("  wrote %s" % args.out)


if __name__ == "__main__":
    main()
