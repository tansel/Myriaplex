#!/usr/bin/env python3
"""Phase 2 driver: train the encoder and check that barcodes separate.

Acceptance is a verification EER on held-out runs plus a two dimensional
projection. If classes do not separate at N=4 this stops being a training
problem and becomes a diagnosis problem, so the script says so loudly rather
than writing a record and moving on.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.io import Manifest  # noqa: E402
from myriaplex.splits import make_split  # noqa: E402
from myriaplex.train import (TrainConfig, train, train_episodic,  # noqa: E402
                             write_record)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def limit_barcodes(man: Manifest, n_barcodes: int, seed: int) -> np.ndarray:
    """Keep the n most abundant barcodes. Phase 2 trains on the smallest
    labelled set, so this is how N=4 is reached from a larger manifest."""
    codes, counts = np.unique(man.barcode_code[man.barcode_code >= 0],
                              return_counts=True)
    keep = set(codes[np.argsort(-counts)[:n_barcodes]].tolist())
    return np.flatnonzero(np.isin(man.barcode_code, list(keep)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "p2_encoder.yaml"))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--n-barcodes", type=int, default=None)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--skip", type=int, default=None)
    ap.add_argument("--max-reads", type=int, default=None,
                    help="cap total reads, for a quick end to end check")
    ap.add_argument("--holdout-barcodes", type=int, default=0,
                    help="hold this many barcodes out of training entirely, "
                         "for the enrolment claim")
    ap.add_argument("--dwell-sigma", type=float, default=None,
                    help="local time warping strength for training reads; "
                         "roughly the coefficient of variation of dwell")
    ap.add_argument("--amp-noise", type=float, default=None,
                    help="amplitude noise, as a fraction of the read's own "
                         "standard deviation")
    ap.add_argument("--amp-noise-per-read", action="store_true",
                    help="draw the noise level per read from U(0, amp_noise) "
                         "instead of applying one fixed level to every read. "
                         "Real reads vary in signal quality about six times "
                         "more than simulated ones, which a fixed level cannot "
                         "reproduce.")
    ap.add_argument("--episodic", action="store_true",
                    help="train with the prototypical objective instead of "
                         "the closed-vocabulary classifier")
    ap.add_argument("--min-read-samples", type=int, default=0,
                    help="drop reads shorter than this many samples from every "
                         "split. Needed when --skip pushes the window past the "
                         "end of short reads: such a read contributes zero "
                         "valid frames, attentive pooling then softmaxes over "
                         "nothing, and the embedding becomes NaN. Reported in "
                         "the split notes so the drop is never silent.")
    ap.add_argument("--norm-ref", default=None,
                    help="START:STOP of a fixed region whose median and MAD "
                         "normalise every window, instead of the window "
                         "normalising itself. Window normalisation is signal "
                         "dependent: a window that is mostly barcode has "
                         "barcode in its statistics, and dividing by them "
                         "cancels part of the thing being measured.")
    ap.add_argument("--resample", action="store_true",
                    help="resample the window to a fixed length instead of "
                         "padding and masking. This is the ablation for the "
                         "claim that preserving dwell time matters.")
    ap.add_argument("--segment", default=None,
                    help="crop each read to its detected adapter instead of a "
                         "fixed window. Pass a chemistry name or 'auto'. This "
                         "is the control for whether the encoder reads the "
                         "barcode or what follows it.")
    ap.add_argument("--segment-pad", type=int, default=0,
                    help="samples kept either side of the detected boundary")
    ap.add_argument("--tag", default="")
    ap.add_argument("--runs-train", default="",
                    help="comma separated run ids, for protocol named_runs")
    ap.add_argument("--runs-val", default="")
    ap.add_argument("--runs-test", default="")
    # Overrides so a sweep can vary one thing at a time from the command line
    # instead of needing a config file per arm. Every one of these is written
    # into the record, so an arm is always recoverable from its own output.
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--subcenters", type=int, default=None)
    ap.add_argument("--max-train-reads", type=int, default=None,
                    help="cap the training split, so sweep arms are matched on "
                         "compute rather than on how much data each drew")
    args = ap.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    manifest_path = args.manifest or os.path.join(ROOT, cfg["data"]["manifest"])
    seed = args.seed if args.seed is not None else cfg["split"]["seed"]
    protocol = args.protocol or cfg["split"]["protocol"]
    n_barcodes = args.n_barcodes if args.n_barcodes is not None else cfg["data"]["n_barcodes"]

    man = Manifest.load(manifest_path)
    print(f"manifest: {len(man)} reads, {man.n_labelled} labelled, "
          f"{len(man.barcodes)} barcodes, {len(man.runs)} runs", flush=True)

    if n_barcodes and n_barcodes < len(man.barcodes):
        rows = limit_barcodes(man, n_barcodes, seed)
        man = man.subset(rows)
        print(f"limited to the {n_barcodes} most abundant barcodes: "
              f"{len(man)} reads", flush=True)

    if args.max_reads and len(man) > args.max_reads:
        rng = np.random.default_rng(seed)
        man = man.subset(np.sort(rng.choice(len(man), args.max_reads,
                                            replace=False)))
        print(f"capped to {len(man)} reads for a quick check", flush=True)

    runs_arg = None
    if protocol in ("named_runs", "paired_protocol"):
        runs_arg = {k: [x for x in v.split(",") if x]
                    for k, v in (("train", args.runs_train),
                                 ("val", args.runs_val),
                                 ("test", args.runs_test))}
    split = make_split(man, protocol, seed,
                       fracs=tuple(cfg["split"].get("fracs", (0.7, 0.15, 0.15))),
                       runs=runs_arg)

    if args.min_read_samples:
        n_before = {k: getattr(split, k).size for k in ("train", "val", "test")}
        keep = man.n_samples >= args.min_read_samples
        for k in ("train", "val", "test"):
            rows = getattr(split, k)
            setattr(split, k, rows[keep[rows]])
        dropped = {k: n_before[k] - getattr(split, k).size
                   for k in ("train", "val", "test")}
        note = (f"dropped reads shorter than {args.min_read_samples:,} samples: "
                + ", ".join(f"{k} {v:,} of {n_before[k]:,}"
                            for k, v in dropped.items()))
        split.notes.append(note)
        print("  " + note, flush=True)
        if min(getattr(split, k).size for k in ("train", "val", "test")) == 0:
            raise SystemExit("the length filter emptied a split; lower "
                             "--min-read-samples or shorten the window")

    if args.max_train_reads and split.train.size > args.max_train_reads:
        # Subsampled inside the training runs only. Val and test keep every
        # read, so the cap changes how much a model learns from and never what
        # it is judged on.
        rng = np.random.default_rng(seed)
        split.train = np.sort(rng.choice(split.train, args.max_train_reads,
                                         replace=False))
        split.notes.append(f"training split capped at {args.max_train_reads:,} "
                           f"reads so sweep arms are matched on compute")
        print(f"capped training split to {split.train.size:,} reads", flush=True)
    print(f"split: {split}", flush=True)
    for n in split.notes:
        print(f"  note: {n}", flush=True)

    for key, val in (("dropout", args.dropout),):
        if val is not None:
            cfg["model"][key] = val
    for key, val in (("margin", args.margin), ("scale", args.scale),
                     ("n_subcenters", args.subcenters)):
        if val is not None:
            cfg["head"][key] = val
    for key, val in (("weight_decay", args.weight_decay), ("lr", args.lr)):
        if val is not None:
            cfg["train"][key] = val

    tcfg = TrainConfig(**cfg["train"])
    if args.epochs is not None:
        tcfg.epochs = args.epochs
    if args.window is not None:
        tcfg.window = args.window
    if args.skip is not None:
        tcfg.skip = args.skip
    if args.dwell_sigma is not None:
        tcfg.augment = dict(tcfg.augment or {})
        tcfg.augment["dwell_sigma"] = args.dwell_sigma
    if args.amp_noise is not None:
        tcfg.augment = dict(tcfg.augment or {})
        tcfg.augment["amp_noise"] = args.amp_noise
        tcfg.augment["amp_noise_per_read"] = bool(args.amp_noise_per_read)
    if args.norm_ref:
        a, b = (int(x) for x in args.norm_ref.split(":"))
        tcfg.norm_ref = (a, b)
        print(f"normalising every window from samples {a:,} to {b:,}, "
              f"not from the window itself", flush=True)
    if args.resample:
        tcfg.resample = True
        print("resampling to a fixed length, so dwell time is discarded",
              flush=True)
    if args.segment is not None:
        tcfg.segment = args.segment
        tcfg.segment_pad = args.segment_pad
    if tcfg.segment:
        print(f"cropping each read to its detected adapter "
              f"({tcfg.segment}, pad {tcfg.segment_pad}), padded to "
              f"{tcfg.window} samples", flush=True)
    else:
        print(f"window {tcfg.window} samples, skipping the first {tcfg.skip}",
              flush=True)

    holdout = None
    if args.holdout_barcodes:
        codes = np.unique(man.barcode_code[man.barcode_code >= 0])
        if args.holdout_barcodes >= codes.size:
            sys.exit(f"cannot hold out {args.holdout_barcodes} of {codes.size}")
        rng = np.random.default_rng(seed)
        holdout = set(rng.choice(codes, args.holdout_barcodes,
                                 replace=False).tolist())
        print("held-out barcodes: "
              + ", ".join(sorted(man.barcodes[c] for c in holdout)), flush=True)

    if args.episodic:
        epi = cfg.get("episodic", {})
        print(f"episodic objective: {epi}", flush=True)
        result = train_episodic(man, split, tcfg, cfg["model"], epi, seed,
                                holdout_codes=holdout)
        head_cfg = {"loss": "prototypical", **epi}
    else:
        result = train(man, split, tcfg, cfg["model"], cfg["head"], seed,
                       args.tag, holdout_codes=holdout)
        head_cfg = cfg["head"]

    device = torch.device(tcfg.device if torch.cuda.is_available() else "cpu")
    path = write_record(result, man, split, tcfg, cfg["model"], head_cfg,
                        seed, device, args.tag)

    print("\n--- acceptance ---")
    print(f"encoder parameters      {result['encoder']['parameters']:,}")
    rf = result["encoder"]["receptive_field_samples"]
    print(f"receptive field samples {rf}  (window {tcfg.window})")
    if rf < tcfg.window:
        print("WARNING: the receptive field is smaller than the window, so the "
              "trunk never sees a whole barcode at once. Raise max_dilation.")
    for name in ("val", "test"):
        v = result.get(name, {}).get("verification", {})
        if "eer" in v:
            print(f"{name:5s} EER {v['eer']:.4f}  "
                  f"same {v['mean_score_same']:.3f} vs "
                  f"different {v['mean_score_different']:.3f}  "
                  f"({v['n_pairs']} pairs)")
        else:
            print(f"{name:5s} {json.dumps(v)}")

    test_eer = result.get("test", {}).get("verification", {}).get("eer")
    if test_eer is not None and test_eer > 0.25:
        print("\nWARNING: barcodes are barely separating on held-out runs. "
              "Nothing downstream works without this, so diagnose before "
              "building the index.")

    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
