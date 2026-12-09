#!/usr/bin/env python3
"""C2: does accuracy hold as the barcode vocabulary grows?

The central figure. Two arms share an encoder and a compute budget, and only
the head differs:

  retrieval  sub-centre ArcFace, then cosine against a reference index
  softmax    an ordinary linear classifier, the design the paper argues against

The softmax arm gets every advantage on purpose. Same encoder, same epochs,
same number of training reads, and a bias term. An undertrained baseline is the
easiest thing for a reviewer to attack, so the comparison is only worth making
if the baseline is given a fair run.

**Compute is matched by capping training reads, not epochs over a growing set.**
Otherwise a larger vocabulary would quietly buy more gradient steps and the
curve would measure data volume rather than vocabulary size.

Also recorded per point, because they are half the argument: final-layer
parameter count, which grows with N for the classifier and not at all for
retrieval, and training wall-clock.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.evaluate import coverage_accuracy_curve, summarise  # noqa: E402
from myriaplex.index import ReferenceIndex  # noqa: E402
from myriaplex.io import Manifest  # noqa: E402
from myriaplex.splits import Split, make_split  # noqa: E402
from myriaplex.train import TrainConfig, embed_split, train  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=10)
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        pass
    stamp = os.path.join(ROOT, "COMMIT")
    return open(stamp).read().strip() if os.path.exists(stamp) else "unknown"


def pick_barcodes(man: Manifest, n: int, seed: int) -> np.ndarray:
    """Choose n barcodes that appear in at least two runs.

    A barcode present in only one run cannot survive a cross-run split, so
    including it would silently shrink the test set rather than the vocabulary.
    """
    ok = []
    for c in np.unique(man.barcode_code):
        if c < 0:
            continue
        if len(set(man.run_code[man.barcode_code == c].tolist())) >= 2:
            ok.append(int(c))
    if len(ok) < n:
        return np.array([], dtype=np.int64)
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(ok, n, replace=False).tolist())
    return np.flatnonzero(np.isin(man.barcode_code, list(keep)))


# Replicate 1 and replicate 2 of the same 96 barcode design. Each barcode
# appears in exactly one run of each, decided by its range, so an arbitrary
# run-level split picks a test run whose range holds none of the chosen
# barcodes. Splitting by replicate is the only grouping that keeps the
# vocabulary shared while changing the flow cell.
REP1 = {"GNXM190404", "GNXM192405", "GNXM194412", "GNXM195413"}
REP2 = {"GNXM374544", "GNXM375544", "GNXM382545", "GNXM385546"}


def split_by_replicate(man: Manifest, seed: int, val_frac: float = 0.15) -> Split:
    """Train on replicate 1, test on replicate 2.

    Validation is carved from the training side, because there is no third
    replicate to spare. Test stays flow-cell disjoint, which is what the
    headline number depends on.
    """
    rows = np.flatnonzero(man.barcode_code >= 0)
    run_names = np.array([man.runs[r] for r in man.run_code[rows]], dtype=object)
    tr = rows[np.isin(run_names, list(REP1))]
    te = rows[np.isin(run_names, list(REP2))]
    if tr.size == 0 or te.size == 0:
        raise ValueError(f"replicate split empty: {tr.size} train, {te.size} test")

    rng = np.random.default_rng(seed)
    shuffled = tr.copy()
    rng.shuffle(shuffled)
    cut = int(round(val_frac * shuffled.size))
    va, tr = np.sort(shuffled[:cut]), np.sort(shuffled[cut:])

    return Split("cross_run", seed, tr, va, te,
                 groups={"kind": "replicate", "train": sorted(REP1),
                         "val": ["carved from replicate 1"], "test": sorted(REP2)},
                 notes=["Train on replicate 1, test on replicate 2: the same "
                        "barcodes on different flow cells. Validation is carved "
                        "from the training replicate, so val is not flow-cell "
                        "disjoint from train; test is."])


def evaluate_softmax(result, device) -> dict:
    """Apply the trained classifier to the held-out run.

    This arm used to be scored on its final training accuracy, which is not a
    comparison with anything. The retrieval arm is scored on the held-out run,
    so the classifier has to be too, or the figure compares a train number
    against a test number and the classifier wins by construction.
    """
    qry = result.get("_test_arrays")
    head_state = result.get("_head_state")
    codes = result.get("class_codes")
    if qry is None or head_state is None:
        return {"error": "missing test arrays or head state"}
    if not codes:
        return {"error": "training did not record class_codes, so head outputs "
                         "cannot be mapped back to manifest barcode codes"}
    w, b = head_state["fc.weight"].to(device), head_state["fc.bias"].to(device)
    e = qry["embeddings"].to(device).float()
    # The head emits 0..N-1 over the barcodes present in training. The manifest
    # labels are global codes. Comparing the two directly scores near zero and
    # looks like a broken classifier rather than a broken comparison.
    local = (e @ w.T + b).argmax(dim=1).cpu().numpy()
    lut = np.asarray(codes)
    pred = lut[local]
    true = qry["labels"].cpu().numpy()
    correct = (pred == true)
    unseen = int((~np.isin(true, lut)).sum())
    return {"n": int(true.size),
            "n_correct": int(correct.sum()),
            "accuracy": round(float(correct.mean()), 5),
            "test_reads_whose_barcode_was_not_in_training": unseen}


def evaluate_retrieval(result, man, split, cfg, device) -> dict:
    """Build the index from held-out reads of the training runs and query the
    held-out run, exactly as Phase 3 does."""
    ref = result.pop("_val_arrays", None)
    qry = result.pop("_test_arrays", None)
    if ref is None or qry is None:
        return {"error": "missing embeddings"}
    idx = ReferenceIndex.build(ref["embeddings"].numpy(), ref["labels"].numpy(),
                               names=man.barcodes)
    names, scores, keep = idx.assign(qry["embeddings"].numpy(), threshold=-1.0)
    true = np.array([man.barcodes[c] for c in qry["labels"].tolist()], dtype=object)
    curve = coverage_accuracy_curve(scores, names, true)
    out = summarise(names, true, scores, keep, curve)
    out["curve"] = curve
    out["n_references"] = len(idx)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "manifest_r1r2_all.npz"))
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "p2_encoder.yaml"))
    ap.add_argument("--vocab-sizes", default="4,12,24,48,96")
    ap.add_argument("--arms", default="retrieval,softmax")
    ap.add_argument("--train-reads", type=int, default=120000,
                    help="training reads per point; fixed so compute is matched")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config))
    man_full = Manifest.load(args.manifest)
    print(f"manifest: {len(man_full)} reads, {man_full.n_labelled} labelled, "
          f"{len(man_full.barcodes)} barcodes, {len(man_full.runs)} runs",
          flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    points = []

    for n in [int(x) for x in args.vocab_sizes.split(",")]:
        rows = pick_barcodes(man_full, n, args.seed)
        if rows.size == 0:
            print(f"\nN={n}: not enough barcodes present in two or more runs, "
                  f"skipping", flush=True)
            continue
        man = man_full.subset(rows)

        for arm in args.arms.split(","):
            print(f"\n=== N={n}, arm={arm} ===", flush=True)
            split = split_by_replicate(man, args.seed)

            # Cap training reads so every point gets the same compute.
            if split.train.size > args.train_reads:
                rng = np.random.default_rng(args.seed)
                split.train = np.sort(rng.choice(split.train, args.train_reads,
                                                 replace=False))
            print(f"  {split}", flush=True)

            tcfg = TrainConfig(**cfg["train"])
            tcfg.epochs = args.epochs
            tcfg.device = str(device)
            head_cfg = dict(cfg["head"])
            if arm == "softmax":
                head_cfg = {"loss": "softmax"}

            t0 = time.time()
            result = train(man, split, tcfg, cfg["model"], head_cfg, args.seed)
            wall = time.time() - t0

            entry = {
                "n_barcodes": n,
                "arm": arm,
                "train_reads": int(split.train.size),
                "test_reads": int(split.test.size),
                "train_wall_s": round(wall, 1),
                "encoder_parameters": result["encoder"]["parameters"],
                "epochs": args.epochs,
                "final_train_acc": result["history"][-1]["train_acc"],
                "test_verification_eer": result["test"]["verification"].get("eer"),
            }

            if arm == "retrieval":
                entry["retrieval"] = evaluate_retrieval(result, man, split, tcfg, device)
                entry["head_parameters"] = 0
                entry["head_note"] = ("no per-class parameters: references are "
                                      "data, and adding a barcode adds a row")
                acc = entry["retrieval"]["at_full_coverage"]["accuracy_on_assigned"]
            else:
                # The classifier's final layer is the cost being measured.
                entry["head_parameters"] = (result["n_classes"]
                                            * cfg["model"].get("embed_dim", 192)
                                            + result["n_classes"])
                entry["softmax_test"] = evaluate_softmax(result, device)
                acc = entry["softmax_test"].get("accuracy")
                if acc is None:
                    raise SystemExit(
                        "classifier could not be scored on the held-out run: "
                        f"{entry['softmax_test'].get('error')}. Refusing to fall "
                        "back to training accuracy, which is what made the "
                        "previous version of this figure wrong.")
                entry["head_note"] = "final layer grows with the vocabulary"
                entry["train_acc_for_reference"] = result["history"][-1]["train_acc"]

            entry["headline_accuracy"] = acc
            points.append(entry)
            print(f"  accuracy {acc:.4f}  head params {entry['head_parameters']:,}  "
                  f"wall {wall:.0f}s", flush=True)

            for k in ("_val_arrays", "_test_arrays", "_encoder_state", "_head_state"):
                result.pop(k, None)

    rec = {
        "phase": 5,
        "experiment": "p5_vocabulary_scaling",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "seed": args.seed,
        "config": vars(args),
        "manifest_summary": man_full.summary(),
        "compute_matched_by": ("a fixed cap on training reads per point, so a "
                               "larger vocabulary does not quietly buy more "
                               "gradient steps"),
        "data_provenance": "real reads, RNA002, DeePlexiCon SCBC barcodes",
        "points": points,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = os.path.join(ROOT, "results",
                       f"p5_scaling_{stamp}{'_' + args.tag if args.tag else ''}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as fh:
        json.dump(rec, fh, indent=2)

    print("\n=== scaling curve ===")
    print(f"  {'N':>5} {'arm':>10} {'accuracy':>9} {'head params':>12} {'wall s':>8}")
    for p in points:
        print(f"  {p['n_barcodes']:>5} {p['arm']:>10} "
              f"{p['headline_accuracy']:>9.4f} {p['head_parameters']:>12,} "
              f"{p['train_wall_s']:>8.0f}")
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
