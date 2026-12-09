"""Command line interface.

Shaped around the claim the paper makes. If barcodes are reference data rather
than model parameters, then the operations a user needs are the ones you would
expect of data: build an index, add a barcode to it, drop one, look at what is
in it, and demultiplex against it. None of those touch the encoder weights.

    myriaplex index build   reads plus labels, plus a checkpoint, to an index
    myriaplex index add     one more barcode, no retraining
    myriaplex index drop    remove a barcode
    myriaplex index show    what is in an index and where it came from
    myriaplex demux         assign reads against an index

`demux` is the only command a routine user runs. The rest exist because the
vocabulary is meant to be editable, which is the whole argument.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

from . import __version__


def _load_encoder(checkpoint: str, device: str):
    import torch
    from .model import (build_encoder, config_from_checkpoint,
                        encoder_state_from_checkpoint)
    # weights_only=True refuses to unpickle arbitrary objects. Checkpoints are
    # downloaded by users, so loading one must not be able to run code. Ours
    # hold only tensors, plain dicts and a list of barcode names, all of which
    # the restricted loader accepts.
    try:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as e:
        raise SystemExit(
            f"{checkpoint}: could not be loaded safely ({type(e).__name__}: {e}).\n"
            "Myriaplex refuses to unpickle arbitrary objects from a checkpoint, "
            "because that would let a downloaded file run code. If you wrote "
            "this checkpoint yourself and trust it, re-save it holding only "
            "tensors and plain values, which is what this project writes.")
    try:
        cfg = config_from_checkpoint(ck)
        state = encoder_state_from_checkpoint(ck)
    except KeyError as e:
        raise SystemExit(f"{checkpoint}: {e}")
    enc = build_encoder(cfg)
    enc.load_state_dict(state)
    enc.eval().to(device)
    return enc, cfg, ck


def _embed(enc, man, rows, cfg, device, batch_size, window, skip, workers):
    import torch
    from .io import WindowDataset, make_loader
    ds = WindowDataset(man, rows, window=window, skip=skip)
    loader = make_loader(ds, batch_size=batch_size, num_workers=workers,
                         shuffle=False)
    out = []
    with torch.no_grad():
        for b in loader:
            e = enc(b["signal"].to(device), b["mask"].to(device))
            out.append(e.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, enc.embed_dim), np.float32)


def _common_signal_args(ap):
    ap.add_argument("--window", type=int, default=8192,
                    help="analysis window in samples. RNA002 uses 8192 from "
                         "sample 1000; RNA004 translocates faster and needs a "
                         "shorter one, so do not carry this across chemistries "
                         "without checking")
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")


def cmd_index_build(a):
    from .io import Manifest
    from .index import ReferenceIndex
    man = Manifest.load(a.manifest)
    enc, cfg, ck = _load_encoder(a.checkpoint, a.device)
    names = list(man.barcodes)

    rows = np.arange(len(man))
    if a.max_per_barcode:
        keep = []
        seen = {}
        for i in rows:
            c = int(man.barcode_code[i])
            if c < 0:
                continue
            if seen.get(c, 0) < a.max_per_barcode:
                keep.append(i)
                seen[c] = seen.get(c, 0) + 1
        rows = np.array(keep)
    rows = rows[man.barcode_code[rows] >= 0]
    if rows.size == 0:
        raise SystemExit("no labelled reads in the manifest")

    emb = _embed(enc, man, rows, cfg, a.device, a.batch_size, a.window, a.skip,
                 a.workers)
    idx = ReferenceIndex(emb.shape[1])
    for c in sorted(set(int(x) for x in man.barcode_code[rows])):
        sel = emb[man.barcode_code[rows] == c]
        idx.enrol(names[c], sel)
    idx.save(a.out, meta={
        "checkpoint": os.path.abspath(a.checkpoint),
        "manifest": os.path.abspath(a.manifest),
        "window": a.window, "skip": a.skip,
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "myriaplex_version": __version__,
    })
    print(f"  {len(idx)} barcodes from {rows.size:,} reads -> {a.out}")
    for n in idx.names:
        print(f"    {n}: {idx.n_enrolled[n]:,} reads")


def cmd_index_add(a):
    from .io import Manifest
    from .index import ReferenceIndex
    idx = ReferenceIndex.load(a.index)
    man = Manifest.load(a.manifest)
    enc, cfg, _ = _load_encoder(a.checkpoint, a.device)
    rows = np.arange(len(man))
    if a.max_reads:
        rows = rows[: a.max_reads]
    emb = _embed(enc, man, rows, cfg, a.device, a.batch_size, a.window, a.skip,
                 a.workers)
    if emb.shape[1] != idx.embed_dim:
        raise SystemExit(f"embedding dimension {emb.shape[1]} does not match "
                         f"the index's {idx.embed_dim}; different checkpoint?")
    was = len(idx)
    idx.enrol(a.name, emb)
    idx.save(a.index, meta=getattr(idx, "meta", {}))
    verb = "added" if len(idx) > was else "replaced"
    print(f"  {verb} {a.name} from {emb.shape[0]:,} reads, "
          f"index now holds {len(idx)} barcodes")
    print("  the encoder was not modified")


def cmd_index_drop(a):
    from .index import ReferenceIndex
    idx = ReferenceIndex.load(a.index)
    if a.name not in idx.names:
        raise SystemExit(f"{a.name!r} is not in this index. It holds: "
                         + ", ".join(map(str, idx.names)))
    idx.drop(a.name)
    out = a.out or a.index
    idx.save(out, meta=getattr(idx, "meta", {}))
    where = "in place" if out == a.index else f"to {out}"
    print(f"  dropped {a.name} {where}, index now holds {len(idx)} barcodes")


def cmd_index_show(a):
    from .index import ReferenceIndex
    idx = ReferenceIndex.load(a.index)
    meta = getattr(idx, "meta", {})
    print(f"  {len(idx)} barcodes, {idx.embed_dim} dimensions")
    for k in ("checkpoint", "manifest", "window", "skip", "built_utc",
              "myriaplex_version"):
        if k in meta:
            print(f"  {k}: {meta[k]}")
    print()
    for n in idx.names:
        print(f"    {n:<24} {idx.n_enrolled.get(n, 0):>8,} reads enrolled")


def cmd_demux(a):
    from .io import Manifest, build_manifest
    from .index import ReferenceIndex
    idx = ReferenceIndex.load(a.index)
    if len(idx) == 0:
        raise SystemExit("the index is empty")

    if a.manifest:
        man = Manifest.load(a.manifest)
    else:
        man, _ = build_manifest([{"path": os.path.join(a.input, "*")}],
                                verbose=False)
    enc, cfg, _ = _load_encoder(a.checkpoint, a.device)
    rows = np.arange(len(man))
    if a.max_reads:
        rows = rows[: a.max_reads]
    emb = _embed(enc, man, rows, cfg, a.device, a.batch_size, a.window, a.skip,
                 a.workers)
    names, scores, keep = idx.assign(emb, threshold=a.threshold)

    n_assigned = int(np.sum(keep))
    with open(a.out, "w") as fh:
        fh.write("read_id\tbarcode\tscore\n")
        for i, r in enumerate(rows):
            rid = man.read_id[r]
            rid = rid.decode() if isinstance(rid, bytes) else str(rid)
            fh.write(f"{rid}\t{names[i] if keep[i] else 'unclassified'}\t"
                     f"{scores[i]:.4f}\n")
    print(f"  {len(rows):,} reads, {n_assigned:,} assigned "
          f"({n_assigned/max(len(rows),1):.1%}), threshold {a.threshold}")
    print(f"  wrote {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="myriaplex",
        description="Retrieval-based demultiplexing of raw nanopore signal. "
                    "Barcodes live in an index and can be added or removed "
                    "without retraining the encoder.")
    ap.add_argument("--version", action="version", version=f"myriaplex {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ix = sub.add_parser("index", help="build and edit a reference index")
    ixs = ix.add_subparsers(dest="subcmd", required=True)

    b = ixs.add_parser("build", help="build an index from labelled reads")
    b.add_argument("--manifest", required=True)
    b.add_argument("--checkpoint", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--max-per-barcode", type=int, default=0,
                   help="0 uses every labelled read")
    _common_signal_args(b)
    b.set_defaults(fn=cmd_index_build)

    ad = ixs.add_parser("add", help="add one barcode without retraining")
    ad.add_argument("--index", required=True)
    ad.add_argument("--manifest", required=True, help="reads for the new barcode")
    ad.add_argument("--checkpoint", required=True)
    ad.add_argument("--name", required=True)
    ad.add_argument("--max-reads", type=int, default=0)
    _common_signal_args(ad)
    ad.set_defaults(fn=cmd_index_add)

    dr = ixs.add_parser("drop", help="remove a barcode")
    dr.add_argument("--index", required=True)
    dr.add_argument("--name", required=True)
    dr.add_argument("--out", default=None,
                    help="write the reduced index here instead of editing the "
                         "original in place. An index is an artefact a result "
                         "may depend on, so overwriting it should be asked for "
                         "rather than assumed.")
    dr.set_defaults(fn=cmd_index_drop)

    sh = ixs.add_parser("show", help="what is in an index and where it came from")
    sh.add_argument("--index", required=True)
    sh.set_defaults(fn=cmd_index_show)

    dx = sub.add_parser("demux", help="assign reads against an index")
    g = dx.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", help="directory of pod5, fast5 or blow5")
    g.add_argument("--manifest", help="a prebuilt manifest")
    dx.add_argument("--index", required=True)
    dx.add_argument("--checkpoint", required=True)
    dx.add_argument("--out", required=True)
    dx.add_argument("--threshold", type=float, default=-1.0,
                    help="cosine below which a read is left unclassified. The "
                         "default assigns everything; see the coverage curve in "
                         "the paper before choosing one")
    dx.add_argument("--max-reads", type=int, default=0)
    _common_signal_args(dx)
    dx.set_defaults(fn=cmd_demux)

    a = ap.parse_args(argv)
    for k in ("max_reads", "max_per_barcode"):
        if getattr(a, k, None) == 0:
            setattr(a, k, None)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
