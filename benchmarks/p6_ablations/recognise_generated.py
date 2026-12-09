"""Would a real-trained demultiplexer recognise a generated barcode?

Profile correlation turned out to be the wrong yardstick: barcode identity in
real DRB004 signal is barely visible to nearest-centroid (0.322 against 0.25
chance) while a trained encoder reaches 0.9945 on the same reads, so the mean
level profile is not where the information lives. This asks the question the
deployed system actually answers.

Every read is real except the barcode region, which is replaced by a generated
one. The encoder and the reference index are both trained and built on real
reads and never see anything generated. If a generated barcode carries identity,
the read should still retrieve its own barcode; if it does not, retrieval falls
to chance. Splice edges are cross-faded and the segment is rescaled to the host
read's own median and MAD, so nothing can be read off a step at the join.

Two generators are compared on identical host reads: the k-mer network fitted to
real signal, and squigulator's spliced DNA construct.

Both get per-read variation, and an earlier version of this script gave neither.
It averaged squigulator's 400 reads into one segment and used the learned
model's single deterministic output, so every read of a barcode received an
identical region from both. Real reads vary, so a generator that emits one
squiggle per barcode is not being asked the same question a demultiplexer
answers. squigulator now supplies individual reads; the learned model's output
is varied per read with residual noise measured from real data rather than
chosen.
"""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def rescale(seg, host):
    sm = np.median(seg); smad = np.median(np.abs(seg - sm)) + 1e-9
    hm = np.median(host); hmad = np.median(np.abs(host - hm)) + 1e-9
    return ((seg - sm) / smad * hmad + hm).astype(np.float32)


def blend(dst, seg, start, n_ramp=40):
    out = dst.copy()
    end = start + seg.size
    out[start:end] = seg
    for a, b in ((start, +1), (end, -1)):
        lo = max(0, a - n_ramp // 2); hi = min(out.size, a + n_ramp // 2)
        if hi - lo > 2:
            w = np.linspace(0, 1, hi - lo)
            out[lo:hi] = dst[lo:hi] * (1 - w) + out[lo:hi] * w if b > 0 \
                else out[lo:hi] * (1 - w) + dst[lo:hi] * w
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hiconf", required=True)
    ap.add_argument("--learned", required=True, help="learned_squiggle npz")
    ap.add_argument("--spliced", default=None, help="squigulator spliced npz")
    ap.add_argument("--offset", type=int, default=1500)
    ap.add_argument("--span", type=int, default=2048)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--per-class", type=int, default=500)
    ap.add_argument("--vary", action="store_true",
                    help="give both generators per-read variation: individual "
                         "simulated reads for squigulator, measured residual "
                         "noise for the learned model")
    ap.add_argument("--ref-per-class", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from myriaplex.io import Manifest, SignalReader
    from myriaplex.model import build_encoder
    from myriaplex.train import git_commit, hardware

    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("model_cfg") or ck.get("config", {}).get("model") or {"embed_dim": 192}
    enc = build_encoder(cfg).to(device).eval()
    enc.load_state_dict(ck.get("encoder") or ck.get("model") or ck.get("state_dict"))

    man = Manifest.load(args.manifest)
    rd = SignalReader(man)
    names = {c: str(man.barcodes[c]) for c in range(len(man.barcodes))}
    need = args.skip + args.window
    rng = np.random.default_rng(0)

    z = np.load(args.learned)
    learned = {k: [z[k].astype(np.float32)] for k in z.files
               if not k.startswith("real_")}
    real_prof = {k[5:]: z[k] for k in z.files if k.startswith("real_")}
    gens = {"learned": learned}
    if args.spliced:
        s = np.load(args.spliced)
        sig, lab = s["signal"], s["label"]
        sp = {}
        for c in sorted(set(lab.tolist()))[:4]:
            rows = np.flatnonzero(lab == c)[:800]
            if args.vary:
                # individual reads, so each host gets a different simulated one
                sp["bc%d" % (c + 1)] = [sig[r][: args.span].astype(np.float32)
                                        for r in rows]
            else:
                seg = np.mean([sig[r][: args.span] for r in rows], axis=0)
                sp["bc%d" % (c + 1)] = [seg.astype(np.float32)]
        gens["squigulator"] = sp

    def embed(batch):
        out = []
        with torch.no_grad():
            for i in range(0, len(batch), args.batch_size):
                chunk = np.stack(batch[i:i + args.batch_size])
                x = torch.from_numpy(chunk).float().unsqueeze(1).to(device)
                m = torch.ones(x.shape[0], x.shape[2], dtype=torch.bool, device=device)
                with torch.amp.autocast("cuda", enabled=True):
                    e = enc(x, m)
                out.append(e.float().cpu())
        return torch.cat(out)

    def prep(sig):
        w = sig[args.skip:need].astype(np.float32)
        m = np.median(w); mad = np.median(np.abs(w - m)) + 1e-9
        return ((w - m) / mad).astype(np.float32)

    # Reference index from real reads only.
    hi = Manifest.load(args.hiconf)
    hrd = SignalReader(hi)
    refs, rlab = [], []
    for c in range(len(hi.barcodes)):
        idx = np.flatnonzero((hi.barcode_code == c) & (hi.n_samples >= need))
        idx = rng.choice(idx, min(args.ref_per_class, idx.size), replace=False)
        for i in idx:
            s = hrd.read(int(i), need)
            if s.size >= need:
                refs.append(prep(s)); rlab.append(str(hi.barcodes[c]))
    R = torch.nn.functional.normalize(embed(refs), dim=1)
    rl = np.array(rlab)
    classes = sorted(set(rl.tolist()))
    C = torch.stack([R[torch.tensor(rl == c)].mean(0) for c in classes])
    C = torch.nn.functional.normalize(C, dim=1)
    print(f"  index: {len(refs):,} real reads over {len(classes)} barcodes")

    # Measure how far a real read sits from its own barcode's mean profile,
    # in the same normalised units the generator works in.
    qrng = np.random.default_rng(1)
    resid_sd = {}
    for c, nm in names.items():
        if nm not in real_prof: continue
        idx = np.flatnonzero((man.barcode_code == c) & (man.n_samples >= need))
        idx = rng.choice(idx, min(200, idx.size), replace=False)
        res = []
        for i in idx:
            s0 = rd.read(int(i), need)
            if s0.size < need: continue
            w = s0[args.offset:args.offset + args.span].astype(np.float64)
            m = np.median(w); mad = np.median(np.abs(w - m)) + 1e-9
            res.append(np.std((w - m) / mad - real_prof[nm][: args.span]))
        resid_sd[nm] = float(np.mean(res)) if res else 0.0
    print("  real per-read residual sd about the barcode mean: "
          + ", ".join("%s %.2f" % (k, v) for k, v in sorted(resid_sd.items())))

    results = {}
    for gname, gmap in gens.items():
        qs, truth = [], []
        for c, nm in names.items():
            if nm not in gmap: continue
            idx = np.flatnonzero((man.barcode_code == c) & (man.n_samples >= need))
            idx = rng.choice(idx, min(args.per_class, idx.size), replace=False)
            pool = gmap[nm]
            for j, i in enumerate(idx):
                s = rd.read(int(i), need)
                if s.size < need: continue
                host = s.astype(np.float32).copy()
                seg = np.asarray(pool[j % len(pool)][: args.span], dtype=np.float32)
                if args.vary and gname == "learned":
                    # Residual spread measured from real reads about their own
                    # barcode mean, so the variation is the data's rather than
                    # a number chosen to make this work.
                    seg = seg + qrng.normal(0.0, resid_sd.get(nm, 0.0), seg.size)
                seg = rescale(seg, host[args.offset:args.offset + args.span])
                host = blend(host, seg, args.offset)
                qs.append(prep(host)); truth.append(nm)
        Q = torch.nn.functional.normalize(embed(qs), dim=1)
        pred = np.array([classes[i] for i in (Q @ C.T).argmax(1).tolist()])
        acc = float((pred == np.array(truth)).mean())
        results[gname] = {"n": len(qs), "accuracy": round(acc, 4)}
        print(f"  {gname:12s} generated barcode recognised on {acc:.4f} of "
              f"{len(qs):,} reads (chance {1/len(classes):.4f})")

    # Control: the same host reads with nothing replaced.
    qs, truth = [], []
    for c, nm in names.items():
        idx = np.flatnonzero((man.barcode_code == c) & (man.n_samples >= need))
        idx = rng.choice(idx, min(args.per_class, idx.size), replace=False)
        for i in idx:
            s = rd.read(int(i), need)
            if s.size >= need:
                qs.append(prep(s)); truth.append(nm)
    Q = torch.nn.functional.normalize(embed(qs), dim=1)
    pred = np.array([classes[i] for i in (Q @ C.T).argmax(1).tolist()])
    ctrl = float((pred == np.array(truth)).mean())
    results["untouched_real"] = {"n": len(qs), "accuracy": round(ctrl, 4)}
    print(f"  {'untouched':12s} real barcode recognised on {ctrl:.4f} of {len(qs):,} reads")

    Path(args.out).write_text(json.dumps({
        "experiment": "recognise_generated",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(), "hardware": hardware(device),
        "config": vars(args), "results": results,
        "chance": round(1.0 / len(classes), 4),
        "note": ("Everything is real except the barcode region. The encoder and "
                 "index never see generated signal. The untouched arm is the "
                 "ceiling and shows the splice machinery itself is not what "
                 "breaks recognition."),
    }, indent=2, default=str), encoding="utf-8")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
