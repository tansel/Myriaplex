#!/usr/bin/env python3
"""Build the trained models that ship with Myriaplex, and check them as shipped.

For each kit this copies the encoder checkpoint behind the paper's figure,
builds its index with `myriaplex index build` from the training runs only, then
runs `myriaplex demux` with exactly those two files on reads of the held-out
run and scores the calls against the manufacturer's labels. The check goes
through the command line rather than the library so that what is verified is
what a user runs.

The labels are Dorado's barcode calls, as in the paper, so the result is
agreement and not accuracy. A release is only written if its agreement is
within 0.005 of the paper's figure for the same checkpoint; otherwise the
script stops and says so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from myriaplex import __version__, cli                          # noqa: E402
from myriaplex.io import Manifest                               # noqa: E402
from myriaplex.provenance import git_commit                     # noqa: E402

KITS = {
    "SQK-DRB004-24": {
        "chemistry": "RNA004 direct RNA",
        "checkpoint": "results/p2_train_20260817T181651Z_hiconf_seed0_checkpoint.pt",
        "index_manifest": "results/manifest_drb004_hiconf.npz",
        "index_runs": "PolyA_1",
        "per_barcode": 10000,
        "query_manifest": "results/manifest_drb004.npz",
        "query_run": "PolyA_2",
        "window": 8192, "skip": 1000,
        "paper_figure": 0.99459,
        "paper_record": "results/shared_agreement_ours_seed0.json",
    },
    "SQK-RBK114-96": {
        "chemistry": "R10.4.1 DNA rapid barcoding",
        "checkpoint": "results/p2_train_20261015T052745Z_dnafull_seed0_checkpoint.pt",
        "index_manifest": "results/manifest_plasmid_rbk96.npz",
        "index_runs": "FBC27737_rep1,FBC27807_rep1",
        "per_barcode": 500,
        "query_manifest": "results/manifest_plasmid_rbk96.npz",
        "query_run": "FBC27848_rep2",
        "window": 8192, "skip": 500,
        "paper_figure": 0.99936,
        "paper_record": "results/dna_agreement_seed0.json",
    },
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kit", required=True, choices=sorted(KITS))
    ap.add_argument("--n-query", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out-dir", default="release")
    a = ap.parse_args()
    k = KITS[a.kit]
    os.chdir(ROOT)
    os.makedirs(a.out_dir, exist_ok=True)
    tag = f"myriaplex_{a.kit}"
    ck = os.path.join(a.out_dir, f"{tag}_encoder.pt")
    ix = os.path.join(a.out_dir, f"{tag}_index.npz")
    shutil.copyfile(k["checkpoint"], ck)

    common = ["--window", str(k["window"]), "--skip", str(k["skip"]),
              "--device", a.device, "--workers", str(a.workers),
              "--batch-size", str(a.batch_size)]
    cli.main(["index", "build", "--manifest", k["index_manifest"],
              "--checkpoint", ck, "--out", ix, "--runs", k["index_runs"],
              "--max-per-barcode", str(k["per_barcode"]),
              "--seed", str(a.seed)] + common)

    man = Manifest.load(k["query_manifest"])
    runs = [str(r) for r in man.runs]
    rows = np.where((man.run_code == runs.index(k["query_run"]))
                    & (man.barcode_code >= 0))[0]
    rng = np.random.default_rng(a.seed)
    if rows.size > a.n_query:
        rows = np.sort(rng.choice(rows, a.n_query, replace=False))
    names = [str(b) for b in man.barcodes]
    truth = {(r.decode() if isinstance(r, bytes) else str(r)): names[int(c)]
             for r, c in zip(man.read_id[rows], man.barcode_code[rows])}

    with tempfile.TemporaryDirectory() as td:
        qm = os.path.join(td, "query.npz")
        man.subset(rows).save(qm)
        calls = os.path.join(td, "calls.tsv")
        # No --window or --skip: the point is that demux takes them from the
        # index, which is what a user relying on the defaults gets.
        cli.main(["demux", "--manifest", qm, "--index", ix, "--checkpoint", ck,
                  "--out", calls, "--device", a.device,
                  "--workers", str(a.workers), "--batch-size", str(a.batch_size)])
        per_read = []
        with open(calls) as fh:
            next(fh)
            for line in fh:
                rid, bc, score = line.rstrip("\n").split("\t")
                per_read.append({"read_id": rid, "pred": bc, "label": truth[rid],
                                 "score": float(score)})

    agree = sum(r["pred"] == r["label"] for r in per_read) / len(per_read)
    ok = abs(agree - k["paper_figure"]) <= 0.005
    import torch
    from myriaplex.train import hardware
    rec = {"experiment": "release_models",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "git_commit": git_commit(), "myriaplex_version": __version__,
           "hardware": hardware(torch.device(a.device)),
           "config": {**vars(a), **k}, "seed": a.seed,
           "files": {os.path.basename(ck): sha256(ck),
                     os.path.basename(ix): sha256(ix)},
           "n_scored": len(per_read),
           "agreement": round(agree, 5),
           "paper_figure": k["paper_figure"],
           "within_tolerance": ok,
           "per_read": per_read,
           "note": ("Agreement with the manufacturer's barcode calls on reads "
                    "of a run the encoder and the index never saw, scored on "
                    "the shipped files through the command line.")}
    out = f"results/release_models_{a.kit}.json"
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"\n  {a.kit}: agreement {agree:.5f} on {len(per_read):,} reads, "
          f"paper {k['paper_figure']}  -> {out}")
    if not ok:
        os.remove(ck); os.remove(ix)
        raise SystemExit("  outside tolerance of the paper's figure; release "
                         "files removed, investigate before shipping")


if __name__ == "__main__":
    main()
