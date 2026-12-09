"""How does simulated RNA004 signal differ from the instrument's?

An encoder trained on simulated barcodes reaches EER 0.0000 within simulation
and 0.2896 against real reads, where chance is 0.25. Something about the
simulated signal is wrong enough that nothing learned on it transfers. This
measures what, rather than guessing.

Both sides are sampled from the barcode-bearing region, which sits at a
different offset in each: about sample 1,500 to 3,500 in real DRB004 reads, and
about 7,500 to 9,500 in the simulated ones because squigulator prepends its own
adapter and poly(A). Comparing the same nominal offset in both would compare a
barcode against a poly(A) tail.

Statistics are reported in raw picoamps and after the median/MAD normalisation
the model applies, because a difference that survives normalisation is one the
encoder actually sees.
"""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def norm(x):
    m = np.median(x); mad = np.median(np.abs(x - m)) + 1e-9
    return (x - m) / mad


def profile(sigs):
    raw_med, raw_mad, raw_rng = [], [], []
    rough, step, ac1, ac10, ac30 = [], [], [], [], []
    for s in sigs:
        x = s.astype(np.float64)
        raw_med.append(np.median(x))
        raw_mad.append(np.median(np.abs(x - np.median(x))))
        raw_rng.append(np.percentile(x, 99) - np.percentile(x, 1))
        z = norm(x)
        rough.append(np.median(np.abs(np.diff(z))))
        k = 30
        n = (z.size // k) * k
        means = z[:n].reshape(-1, k).mean(1)
        step.append(np.median(np.abs(np.diff(means))))
        zc = z - z.mean()
        den = (zc * zc).sum() + 1e-9
        for lag, acc in ((1, ac1), (10, ac10), (30, ac30)):
            acc.append(float((zc[:-lag] * zc[lag:]).sum() / den))
    def ms(v):
        v = np.asarray(v, dtype=float)
        return float(v.mean()), float(v.std())
    return {"raw_median_pA": ms(raw_med), "raw_mad_pA": ms(raw_mad),
            "raw_p1_p99_range_pA": ms(raw_rng), "roughness": ms(rough),
            "step_30samp": ms(step), "autocorr_lag1": ms(ac1),
            "autocorr_lag10": ms(ac10), "autocorr_lag30": ms(ac30)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-manifest", required=True)
    ap.add_argument("--sim-manifest", required=True)
    ap.add_argument("--real-offset", type=int, default=1500)
    ap.add_argument("--sim-offset", type=int, default=7500)
    ap.add_argument("--span", type=int, default=2048)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from myriaplex.io import Manifest, SignalReader

    def grab(path, off):
        man = Manifest.load(path)
        rd = SignalReader(man)
        need = off + args.span
        elig = np.flatnonzero(man.n_samples >= need)
        rng = np.random.default_rng(0)
        elig = rng.choice(elig, min(args.n, elig.size), replace=False)
        out = []
        for i in elig:
            s = rd.read(int(i), need)
            if s.size >= need:
                out.append(s[off:need])
        return out

    real = grab(args.real_manifest, args.real_offset)
    sim = grab(args.sim_manifest, args.sim_offset)
    print(f"  real {len(real)} reads at offset {args.real_offset:,}, "
          f"simulated {len(sim)} at {args.sim_offset:,}, span {args.span:,}")

    pr, ps = profile(real), profile(sim)
    print(f"\n  {'statistic':22s} {'real':>20s} {'simulated':>20s}   ratio")
    rows = {}
    for k in pr:
        rm, rs = pr[k]; sm, ss = ps[k]
        ratio = sm / rm if rm else float("nan")
        rows[k] = {"real_mean": rm, "real_sd": rs,
                   "sim_mean": sm, "sim_sd": ss, "sim_over_real": ratio}
        print(f"  {k:22s} {rm:9.4f} +/-{rs:7.4f} {sm:9.4f} +/-{ss:7.4f}   {ratio:6.2f}x")

    rec = {"experiment": "compare_sim_real_signal",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "config": vars(args), "n_real": len(real), "n_sim": len(sim),
           "statistics": rows,
           "note": ("Sampled from the barcode-bearing region of each, which sits "
                    "at different offsets because squigulator prepends its own "
                    "adapter and poly(A). Roughness is the MAD of the first "
                    "difference; step is the MAD between adjacent 30-sample "
                    "means, roughly one base at this chemistry.")}
    Path(args.out).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
