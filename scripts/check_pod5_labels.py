#!/usr/bin/env python3
"""Do the downloaded runs carry per-read barcode labels?

This is the gate for Phase 2. Without labels there is no supervised training
set and no cross-run split, and the answer decides whether the 4-barcode
training set can come from real data or has to come from somewhere else.

Looks in the three places a label can hide: the directory layout, any
non-signal file shipped alongside, and the pod5 metadata itself. Reports what
is actually there, and says plainly when nothing is.
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE = os.path.join(ROOT, "data", "warpdemux_rna004", "extracted")

BARCODE_HINT = re.compile(r"(bc[_-]?\d+|barcode[_-]?\d+|BC\d+)", re.I)


def describe_run(run_dir: str) -> dict:
    name = os.path.basename(run_dir)
    pod5s = sorted(glob.glob(os.path.join(run_dir, "**", "*.pod5"), recursive=True))
    others = [p for p in glob.glob(os.path.join(run_dir, "**", "*"), recursive=True)
              if os.path.isfile(p) and not p.endswith(".pod5")]

    # A bc_NN directory in the path is how some releases encode ground truth.
    dir_hits = Counter()
    for p in pod5s:
        rel = os.path.relpath(p, run_dir)
        for part in os.path.dirname(rel).split(os.sep):
            if BARCODE_HINT.search(part):
                dir_hits[part] += 1

    info = {
        "run": name,
        "n_pod5_files": len(pod5s),
        "barcode_dirs_in_path": dict(dir_hits),
        "non_signal_files": [os.path.relpath(p, run_dir) for p in others[:20]],
        "n_non_signal_files": len(others),
    }

    if not pod5s:
        info["status"] = "no pod5 files found"
        return info

    try:
        import pod5
    except ImportError:
        info["status"] = "pod5 python package not installed, cannot read metadata"
        return info

    with pod5.Reader(pod5s[0]) as rd:
        n_seen, tag_keys = 0, Counter()
        first = None
        for r in rd.reads():
            n_seen += 1
            if first is None:
                ri = r.run_info
                first = {
                    "read_id": str(r.read_id),
                    "num_samples": int(r.num_samples),
                    "sample_rate": getattr(ri, "sample_rate", None),
                    "sequencing_kit": getattr(ri, "sequencing_kit", None),
                    "flow_cell_id": getattr(ri, "flow_cell_id", None),
                    "acquisition_id": getattr(ri, "acquisition_id", None),
                    "experiment_name": getattr(ri, "experiment_name", None),
                    "sample_id": getattr(ri, "sample_id", None),
                }
                ctx = dict(getattr(ri, "context_tags", {}) or {})
                trk = dict(getattr(ri, "tracking_id", {}) or {})
                first["context_tags"] = ctx
                tag_keys.update(ctx.keys())
                tag_keys.update(trk.keys())
                # A barcode would show up as a tag value somewhere.
                hits = {k: v for k, v in {**ctx, **trk}.items()
                        if BARCODE_HINT.search(str(v)) or "barcode" in k.lower()}
                first["barcode_like_tags"] = hits
            if n_seen >= 200:
                break
        info["reads_sampled"] = n_seen
        info["first_read"] = first

    labelled = bool(dir_hits) or bool(first and first.get("barcode_like_tags"))
    info["labels_found"] = labelled
    info["status"] = ("labels present" if labelled else
                      "NO per-read barcode labels in the layout or the pod5 metadata")
    return info


def main():
    if not os.path.isdir(BASE):
        print(f"nothing extracted yet at {BASE}")
        return

    runs = sorted(d for d in glob.glob(os.path.join(BASE, "*"))
                  if os.path.isdir(d))
    if not runs:
        print(f"no extracted runs under {BASE}")
        return

    out = []
    for d in runs:
        info = describe_run(d)
        out.append(info)
        print(f"\n=== {info['run']} ===")
        print(f"  pod5 files      {info['n_pod5_files']}")
        print(f"  barcode dirs    {info['barcode_dirs_in_path'] or 'none'}")
        print(f"  other files     {info['n_non_signal_files']}"
              + (f" e.g. {info['non_signal_files'][:5]}"
                 if info['non_signal_files'] else ""))
        fr = info.get("first_read") or {}
        if fr:
            print(f"  kit             {fr.get('sequencing_kit')}")
            print(f"  flow cell       {fr.get('flow_cell_id')}")
            print(f"  sample id       {fr.get('sample_id')}")
            print(f"  barcode tags    {fr.get('barcode_like_tags') or 'none'}")
        print(f"  -> {info['status']}")

    dst = os.path.join(ROOT, "results", "pod5_label_check.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=2, default=str)

    n_lab = sum(1 for i in out if i.get("labels_found"))
    print(f"\n{n_lab} of {len(out)} runs carry barcode labels")
    if n_lab == 0:
        print("Phase 2 cannot start on this data as it stands. The reads are "
              "real and multi-run, but with no per-read truth there is nothing "
              "to train against. The labels would have to come from the "
              "WarpDemuX paper's own metadata or from basecalling, and that is "
              "a decision to make rather than assume.")
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
