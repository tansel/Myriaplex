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


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _device(name: str) -> str:
    if name != "auto":
        return name
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEFAULT_WINDOW, DEFAULT_SKIP = 8192, 1000


def _window_from_index(a, idx) -> None:
    """Use the window the index was built with unless one was given.

    An index only means something for the window it was built over: embed a
    read over a different stretch of signal and it lands somewhere the
    references never were. The DNA model uses skip 500 and the RNA models
    1000, so a fixed default would silently cost accuracy on one of them.
    """
    meta = getattr(idx, "meta", {})
    for k, d in (("window", DEFAULT_WINDOW), ("skip", DEFAULT_SKIP)):
        if getattr(a, k) is None:
            setattr(a, k, int(meta.get(k, d)))
        elif k in meta and int(meta[k]) != getattr(a, k):
            print(f"  warning: --{k} {getattr(a, k)} differs from the "
                  f"{meta[k]} this index was built with", file=sys.stderr)


def _check_pair(a, idx) -> None:
    """Warn when the checkpoint is not the one the index was built with."""
    want = getattr(idx, "meta", {}).get("checkpoint_sha256")
    if want and _sha256(a.checkpoint) != want:
        print("  warning: this checkpoint is not the one the index was built "
              "with, so the references and the reads are embedded by different "
              "encoders and the calls are meaningless", file=sys.stderr)


def _common_signal_args(ap, from_index: bool):
    where = ("the value recorded in the index" if from_index
             else f"{DEFAULT_WINDOW} for --window and {DEFAULT_SKIP} for --skip")
    ap.add_argument("--window", type=int, default=None,
                    help=f"analysis window in samples (default: {where}). The "
                         "right value depends on chemistry; do not carry one "
                         "across chemistries without checking")
    ap.add_argument("--skip", type=int, default=None,
                    help="samples skipped at the start of each read before the "
                         f"window begins (default: {where})")
    ap.add_argument("--batch-size", type=int, default=256,
                    help="reads embedded per batch (default 256); lower it if "
                         "the device runs out of memory")
    ap.add_argument("--workers", type=int, default=4,
                    help="processes reading signal from disk (default 4)")
    ap.add_argument("--device", default="auto",
                    help="cuda:N, mps or cpu (default: the first CUDA GPU, "
                         "else Apple's GPU, else the CPU)")


def cmd_index_build(a):
    from .io import Manifest
    from .index import ReferenceIndex
    a.window = DEFAULT_WINDOW if a.window is None else a.window
    a.skip = DEFAULT_SKIP if a.skip is None else a.skip
    a.device = _device(a.device)
    man = Manifest.load(a.manifest)
    enc, cfg, ck = _load_encoder(a.checkpoint, a.device)
    names = list(man.barcodes)

    rows = np.arange(len(man))
    if a.runs:
        runs = [r.decode() if isinstance(r, bytes) else str(r) for r in man.runs]
        want = a.runs.split(",")
        missing = [r for r in want if r not in runs]
        if missing:
            raise SystemExit(f"runs not in the manifest: {', '.join(missing)}. "
                             f"It holds: {', '.join(runs)}")
        codes = [runs.index(r) for r in want]
        rows = rows[np.isin(man.run_code[rows], codes)]
    rows = rows[man.barcode_code[rows] >= 0]
    if a.max_per_barcode:
        rng = np.random.default_rng(a.seed)
        keep = []
        for c in np.unique(man.barcode_code[rows]):
            pool = rows[man.barcode_code[rows] == c]
            if pool.size > a.max_per_barcode:
                pool = rng.choice(pool, a.max_per_barcode, replace=False)
            keep.append(pool)
        rows = np.sort(np.concatenate(keep))
    if rows.size == 0:
        raise SystemExit("no labelled reads in the manifest")

    emb = _embed(enc, man, rows, cfg, a.device, a.batch_size, a.window, a.skip,
                 a.workers)
    idx = ReferenceIndex(emb.shape[1])
    for c in sorted(set(int(x) for x in man.barcode_code[rows])):
        sel = emb[man.barcode_code[rows] == c]
        idx.enrol(str(names[c]), sel)
    # File names and a checksum rather than paths: an index is shared, and a
    # path on the machine that built it tells the next reader nothing.
    idx.save(a.out, meta={
        "checkpoint": os.path.basename(a.checkpoint),
        "checkpoint_sha256": _sha256(a.checkpoint),
        "manifest": os.path.basename(a.manifest),
        "runs": a.runs.split(",") if a.runs else None,
        "window": a.window, "skip": a.skip,
        "max_per_barcode": a.max_per_barcode, "seed": a.seed,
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
    _window_from_index(a, idx)
    _check_pair(a, idx)
    a.device = _device(a.device)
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
    for k in ("checkpoint", "checkpoint_sha256", "manifest", "runs", "window",
              "skip", "built_utc", "myriaplex_version"):
        if meta.get(k) is not None:
            print(f"  {k}: {meta[k]}")
    print()
    for n in idx.names:
        print(f"    {n:<24} {idx.n_enrolled.get(n, 0):>8,} reads enrolled")


def cmd_index_upgrade(a):
    from .index import ReferenceIndex
    idx = ReferenceIndex.load(a.index, trust=True)
    idx.save(a.out, meta=getattr(idx, "meta", {}))
    print(f"  wrote {a.out} in the current format, which opens without pickle")


def cmd_demux(a):
    from .io import Manifest, build_manifest
    from .index import ReferenceIndex
    idx = ReferenceIndex.load(a.index)
    if len(idx) == 0:
        raise SystemExit("the index is empty")
    _window_from_index(a, idx)
    _check_pair(a, idx)
    a.device = _device(a.device)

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
          f"({n_assigned/max(len(rows),1):.1%}), threshold {a.threshold}, "
          f"window {a.window} from sample {a.skip}, on {a.device}")
    print(f"  wrote {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="myriaplex",
        description="Retrieval-based demultiplexing of raw nanopore signal. "
                    "Barcodes live in an index and can be added or removed "
                    "without retraining the encoder.",
        epilog="Run 'myriaplex <command> --help' for the options of each "
               "command. Documentation: https://github.com/tansel/Myriaplex")
    ap.add_argument("--version", action="version", version=f"myriaplex {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    ix = sub.add_parser("index", help="build, edit and inspect a reference index",
                        description="Build, edit and inspect a reference index: "
                                    "one reference embedding per barcode.")
    ixs = ix.add_subparsers(dest="subcmd", required=True, metavar="subcommand")

    b = ixs.add_parser("build", help="build an index from labelled reads",
                       description="Embed labelled reads with a trained encoder "
                                   "and average them into one reference per "
                                   "barcode.")
    b.add_argument("--manifest", required=True,
                   help="manifest (.npz) of reads with barcode labels")
    b.add_argument("--checkpoint", required=True,
                   help="trained encoder checkpoint (.pt)")
    b.add_argument("--out", required=True, help="index file to write (.npz)")
    b.add_argument("--runs", default=None,
                   help="comma-separated sequencing runs to take references "
                        "from (default: every run in the manifest). Keep the "
                        "runs you will demultiplex out of the index")
    b.add_argument("--max-per-barcode", type=int, default=0,
                   help="enrol at most this many reads per barcode, sampled at "
                        "random (default 0: every labelled read)")
    b.add_argument("--seed", type=int, default=0,
                   help="seed for that sampling (default 0)")
    _common_signal_args(b, from_index=False)
    b.set_defaults(fn=cmd_index_build)

    ad = ixs.add_parser("add", help="add one barcode without retraining",
                        description="Enrol a new barcode from its reads. The "
                                    "encoder is not modified; this works for "
                                    "barcodes of a chemistry the encoder has "
                                    "seen.")
    ad.add_argument("--index", required=True, help="index to add to, in place")
    ad.add_argument("--manifest", required=True,
                    help="manifest of reads for the new barcode")
    ad.add_argument("--checkpoint", required=True,
                    help="the encoder the index was built with")
    ad.add_argument("--name", required=True,
                    help="name for the barcode; an existing name is replaced")
    ad.add_argument("--max-reads", type=int, default=0,
                    help="use at most this many reads (default 0: all)")
    _common_signal_args(ad, from_index=True)
    ad.set_defaults(fn=cmd_index_add)

    dr = ixs.add_parser("drop", help="remove a barcode",
                        description="Remove one barcode from an index.")
    dr.add_argument("--index", required=True, help="index to remove it from")
    dr.add_argument("--name", required=True, help="barcode to remove")
    dr.add_argument("--out", default=None,
                    help="write the reduced index here instead of editing the "
                         "original in place. An index is an artefact a result "
                         "may depend on, so overwriting it should be asked for "
                         "rather than assumed.")
    dr.set_defaults(fn=cmd_index_drop)

    sh = ixs.add_parser("show", help="what is in an index and where it came from",
                        description="List the barcodes in an index and the "
                                    "checkpoint, window and reads it was built "
                                    "from.")
    sh.add_argument("--index", required=True, help="index to describe")
    sh.set_defaults(fn=cmd_index_show)

    up = ixs.add_parser("upgrade", help="convert an index from the old format",
                        description="Indexes written before version 1.0.0 need "
                                    "pickle to open, which means opening one "
                                    "can run code. Convert one you made "
                                    "yourself, once; never upgrade a file you "
                                    "downloaded.")
    up.add_argument("--index", required=True, help="old-format index")
    up.add_argument("--out", required=True, help="where to write the new one")
    up.set_defaults(fn=cmd_index_upgrade)

    dx = sub.add_parser("demux", help="assign reads against an index",
                        description="Assign each read to its nearest barcode in "
                                    "an index. Writes a tab-separated file with "
                                    "read_id, barcode and score per read.")
    g = dx.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", help="directory of pod5, fast5 or blow5 files")
    g.add_argument("--manifest", help="a prebuilt manifest (.npz) instead")
    dx.add_argument("--index", required=True, help="reference index (.npz)")
    dx.add_argument("--checkpoint", required=True,
                    help="the encoder checkpoint the index was built with")
    dx.add_argument("--out", required=True, help="output file (.tsv)")
    dx.add_argument("--threshold", type=float, default=-1.0,
                    help="cosine score below which a read is written as "
                         "unclassified. The default, -1, assigns every read; "
                         "raising it trades reads assigned for accuracy")
    dx.add_argument("--max-reads", type=int, default=0,
                    help="stop after this many reads (default 0: all)")
    _common_signal_args(dx, from_index=True)
    dx.set_defaults(fn=cmd_demux)

    a = ap.parse_args(argv)
    for k in ("max_reads", "max_per_barcode"):
        if getattr(a, k, None) == 0:
            setattr(a, k, None)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
