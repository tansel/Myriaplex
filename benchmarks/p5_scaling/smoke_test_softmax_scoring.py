"""Train one tiny softmax point and check the classifier scores above chance.

The first version of evaluate_softmax compared head outputs, which are 0..N-1
over the barcodes present in training, against global manifest codes. It scored
0.0000, which reads as a broken classifier rather than a broken comparison.
"""
import os, sys, yaml
import numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/Dev/Myriaplex"))
sys.path.insert(0, os.path.expanduser("~/Dev/Myriaplex/benchmarks/p5_scaling"))
from myriaplex.io import Manifest
from myriaplex.splits import make_split
from myriaplex.train import TrainConfig, train
from run_scaling import evaluate_softmax

R = os.path.expanduser("~/Dev/Myriaplex")
cfg = yaml.safe_load(open(f"{R}/configs/p2_encoder.yaml"))
man = Manifest.load(f"{R}/results/manifest_r1r2_all.npz")

# Smallest useful case: 4 barcodes, 2 epochs, just enough to beat chance.
codes = sorted(set(man.barcode_code.tolist()))[:4]
keep = np.isin(man.barcode_code, codes)
sub = man.subset(np.where(keep)[0])
split = make_split(sub, protocol="cross_run", seed=0)
print("split sizes:", {k: int(getattr(split,k).size) for k in ("train","val","test")})
tcfg = TrainConfig(**{**cfg.get("train", {}), "epochs": 2, "num_workers": 4})
dev = torch.device("cuda:0")
res = train(sub, split, tcfg, cfg["model"], {"loss": "softmax"}, seed=0)

print(f"\nclass_codes recorded: {res.get('class_codes')}")
print(f"train acc (final):    {res['history'][-1]['train_acc']:.4f}")
out = evaluate_softmax(res, dev)
print(f"evaluate_softmax:     {out}")
n_cls = res["n_classes"]
print(f"\nchance for {n_cls} classes: {1/n_cls:.4f}")
acc = out.get("accuracy")
if acc is None:
    print("FAIL: no accuracy returned")
elif acc <= 1.0 / n_cls:
    print(f"FAIL: {acc:.4f} is at or below chance, mapping still wrong")
else:
    print(f"PASS: {acc:.4f} is above chance, the mapping works")
