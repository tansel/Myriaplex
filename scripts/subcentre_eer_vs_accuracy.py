"""EER and retrieval accuracy for the same models on the same split.

The sweep measured EER on its own split and the head-to-head measured accuracy
on another, so no model had been scored both ways. These embeddings are already
on disk, so the pairing costs nothing.
"""
import json, glob, os, sys, statistics as st
import numpy as np
import torch
sys.path.insert(0, os.path.expanduser("~/Dev/Myriaplex"))
from myriaplex.train import verification_eer
from myriaplex.index import ReferenceIndex
from myriaplex.io import Manifest

R = os.path.expanduser("~/Dev/Myriaplex")
man = Manifest.load(f"{R}/results/manifest_r1r2_1to24.npz")

def score(tag):
    e = sorted(glob.glob(f"{R}/results/p2_train_*{tag}_embeddings.npz"))
    i = sorted(glob.glob(f"{R}/results/p3_index_*{tag}.json"))
    if not e: return None
    z = np.load(e[-1], allow_pickle=True)
    out = {}
    for split in ("val", "test"):
        r = verification_eer(torch.from_numpy(z[f"{split}_embeddings"]).float(),
                             torch.from_numpy(z[f"{split}_labels"]).long(), seed=0)
        out[f"{split}_eer"] = r.get("eer")
    if i:
        k0 = json.load(open(i[-1]))["k_sweep"]["0"]
        out["acc"] = k0["at_full_coverage"]["accuracy_on_assigned"]
        out["acc95"] = k0["at_coverage_95"]["accuracy"]
    return out

BASE = ("hailoenv_baseline_seed0", "h2h_strided_seed1", "h2h_strided_seed2")
SUBC = ("h2h_subc1_seed0", "h2h_subc1_seed1", "h2h_subc1_seed2")

print(f"{'model':<26}{'val EER':>9}{'test EER':>10}{'accuracy':>10}{'@95':>9}")
res = {}
for tag in BASE + SUBC:
    r = score(tag)
    if not r: print(f"{tag:<26} missing"); continue
    res[tag] = r
    print(f"{tag:<26}{r['val_eer']:>9.4f}{r['test_eer']:>10.4f}"
          f"{r.get('acc',float('nan')):>10.4f}{r.get('acc95',float('nan')):>9.4f}")

base = [res[t] for t in BASE if t in res]
subc = [res[t] for t in SUBC if t in res]
if base and subc:
    print(f"\nsub-centres 1 against 3, same split, one factor changed "
          f"({len(base)} baseline seeds, {len(subc)} subc1 seeds):")
    for k, label, better in (("test_eer","test EER","lower"), ("acc","accuracy","higher"),
                             ("acc95","accuracy at 95% coverage","higher")):
        b = [x[k] for x in base if x.get(k) is not None]
        v = [x[k] for x in subc if x.get(k) is not None]
        if not b or not v: continue
        bsd, vsd = st.stdev(b) if len(b) > 1 else 0.0, st.stdev(v) if len(v) > 1 else 0.0
        d = st.mean(v) - st.mean(b)
        good = (d < 0) if better == "lower" else (d > 0)
        # How big is the effect against the baseline's own seed-to-seed spread?
        mult = abs(d) / bsd if bsd else float("inf")
        print(f"  {label:<26} baseline {st.mean(b):.4f} +/- {bsd:.4f}   "
              f"subc1 {st.mean(v):.4f} +/- {vsd:.4f}   {d:+.4f}  "
              f"{'better' if good else 'WORSE'}, {mult:.1f}x the baseline spread")
