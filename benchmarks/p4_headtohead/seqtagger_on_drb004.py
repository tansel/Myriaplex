"""Can SeqTagger's RNA004 model read Oxford Nanopore's SQK-DRB004-24 barcodes?

This decides whether the claim "no public tool outside Oxford Nanopore
demultiplexes this kit from raw signal" is a measurement or an assertion, so it
is worth being careful about what it can show.

SeqTagger ships a `b04_RNA004` model whose `barcodes.fa` holds four 20-mers.
Whether those are ONT's kit barcodes cannot be settled by looking at the
basecalls: Dorado trims the barcode before writing the BAM, which was checked
rather than assumed. Consensus prefixes over 5,000 score-1.0 reads per barcode
reach no position above 60% agreement, and the four barcodes differ from each
other at only 44 to 48 of 60 positions, which is what four sets of transcript
starts look like. So the sequences are gone and the only test left is to run the
tool on the signal.

Both tools are scored on exactly the same reads: the intersection of the reads
SeqTagger emitted and the reads Dorado labelled. Coverage is reported separately
from accuracy, because SeqTagger declines reads and a tool that answers less
often should not be compared on accuracy alone.

Labels are Dorado's calls, so this measures agreement with Dorado for both
tools, not correctness. That cuts against us if anything: Dorado is the system
our own training labels come from, and SeqTagger has never seen it.
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=False)
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               capture_output=True, text=True, check=False)
        c = out.stdout.strip() or "unknown"
        return c + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demux", required=True, help="SeqTagger data.demux.tsv.gz")
    ap.add_argument("--labels", required=True,
                    help="read_id, barcode, Dorado score, tab separated")
    ap.add_argument("--gpu", default="RTX A4000")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lab, score = {}, {}
    with open(args.labels, encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                lab[p[0]] = p[1]
                score[p[0]] = float(p[2])
    print(f"  {len(lab):,} reads carry a Dorado call")

    opener = gzip.open if args.demux.endswith(".gz") else open
    calls, n_rows, header = {}, 0, None
    with opener(args.demux, "rt", encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if header is None:
                header = p
                # The barcode column was mis-read once as adapter_end, which
                # produced a meaningless 0.88. Find it by name.
                if "barcode" not in header:
                    raise SystemExit(f"no barcode column in {header}")
                bi = header.index("barcode")
                ri = header.index("read_id")
                continue
            n_rows += 1
            calls[p[ri]] = p[bi]
    print(f"  SeqTagger emitted {n_rows:,} rows, {len(calls):,} unique reads")
    print(f"  columns: {header}")

    shared = [r for r in calls if r in lab]
    print(f"  {len(shared):,} reads scored by both")
    if not shared:
        raise SystemExit("no overlap between SeqTagger's output and the labels")

    dist = Counter(calls[r] for r in shared)
    print("  what SeqTagger called them: "
          + ", ".join(f"{k}:{v:,}" for k, v in dist.most_common(8)))

    def norm(v: str) -> str:
        d = "".join(c for c in str(v) if c.isdigit())
        return d.lstrip("0") or ""

    unclassified = [r for r in shared if not norm(calls[r])]
    classified = [r for r in shared if norm(calls[r])]
    agree = sum(1 for r in classified if norm(calls[r]) == norm(lab[r]))
    cov = len(classified) / len(shared)
    acc = agree / len(classified) if classified else 0.0
    print(f"\n  coverage {cov:.4f} ({len(classified):,} of {len(shared):,})")
    print(f"  agreement with Dorado on the reads it called: {acc:.4f}")
    print(f"  chance with 4 barcodes: 0.2500")

    buckets = []
    for lo, hi in [(1.0, 1.01), (0.96, 1.0), (0.92, 0.96), (0.88, 0.92), (0.0, 0.88)]:
        m = [r for r in classified if lo <= score[r] < hi]
        if len(m) < 50:
            continue
        a = sum(1 for r in m if norm(calls[r]) == norm(lab[r])) / len(m)
        tag = "= 1.00" if lo == 1.0 else f"{lo:.2f} to {hi:.2f}"
        print(f"    Dorado {tag:>13s}  {len(m):>7,} reads   agreement {a:.4f}")
        buckets.append({"lo": lo, "hi": hi, "n": len(m), "agreement": round(a, 5)})

    rec = {
        "experiment": "seqtagger_on_drb004",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "hardware": {"gpu": args.gpu},
        "config": vars(args),
        "model": "b04_RNA004, shipped in lpryszcz/seqtagger@sha256:c8290e5373c2",
        "n_labelled": len(lab),
        "n_seqtagger_reads": len(calls),
        "n_scored_by_both": len(shared),
        "n_unclassified": len(unclassified),
        "coverage": round(cov, 5),
        "agreement": round(acc, 5),
        "chance": 0.25,
        "by_confidence": buckets,
        "call_distribution": dict(dist.most_common(24)),
        "per_read_predictions": args.demux,
        "note": ("Agreement with Dorado, not accuracy: no independent barcode "
                 "labels exist for this release. Both tools scored on the same "
                 "reads. Dorado trims the barcode from the basecalls, checked "
                 "by consensus prefix, so a sequence search of the BAMs cannot "
                 "answer this question and only a run on signal can."),
    }
    Path(args.out).write_text(json.dumps(rec, indent=2, default=str),
                              encoding="utf-8")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
