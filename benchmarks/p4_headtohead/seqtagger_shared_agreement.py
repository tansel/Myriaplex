"""SeqTagger's agreement with Dorado on the shared 100,000-read DRB004 set.

Table 5 quotes SeqTagger at 0.2167 on "the same 100,000 reads", but no record
holds that figure. The only SeqTagger DRB004 records score every read the two
tools share (838,589) and report 0.2117. Our own tool is recorded on the shared
subset in `results/shared_agreement_ours_seed*.json`, so the comparison in the
table is only like for like if SeqTagger is scored on the same read-id list.

This does that. The scoring convention is copied from
`seqtagger_on_drb004.py` deliberately, including `norm()`, so the two records
differ only in which reads are scored.

Labels are Dorado's calls, so this is agreement, not accuracy.
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def norm(v: str) -> str:
    """Barcode to bare digits, as in seqtagger_on_drb004.py."""
    d = "".join(c for c in str(v) if c.isdigit())
    return d.lstrip("0") or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demux", required=True, help="SeqTagger data.demux.tsv.gz")
    ap.add_argument("--labels", required=True,
                    help="read_id, barcode, Dorado score, tab separated")
    ap.add_argument("--read-ids", required=True,
                    help="one read_id per line, header allowed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    want = set()
    with open(args.read_ids, encoding="utf-8") as fh:
        for line in fh:
            r = line.strip()
            if r and r != "read_id":
                want.add(r)
    print(f"  read-id list: {len(want):,}")

    lab = {}
    with open(args.labels, encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[0] in want:
                lab[p[0]] = p[1]
    print(f"  {len(lab):,} of those carry a Dorado call")

    calls = {}
    with gzip.open(args.demux, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        if "barcode" not in header:
            raise SystemExit(f"no barcode column in {header}")
        bi = header.index("barcode")
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if p and p[0] in want:
                calls[p[0]] = p[bi]
    print(f"  {len(calls):,} of those carry a SeqTagger call")

    shared = sorted(set(lab) & set(calls))
    classified = [r for r in shared if norm(calls[r])]
    agree = sum(1 for r in classified if norm(calls[r]) == norm(lab[r]))
    acc = agree / len(classified) if classified else 0.0
    cov = len(classified) / len(shared) if shared else 0.0

    # Chance from the two callers' marginals, same as the ONT-barcode record.
    lc = Counter(norm(lab[r]) for r in classified)
    cc = Counter(norm(calls[r]) for r in classified)
    n = len(classified)
    chance = sum((lc[k] / n) * (cc[k] / n) for k in set(lc) | set(cc)) if n else 0.0

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:
        commit = "unknown"

    rec = {
        "experiment": "seqtagger_shared_agreement",
        "question": ("Does SeqTagger reach 0.2167 on the shared 100,000-read "
                     "subset, as Table 5 states? No record held that figure."),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "hardware": {"note": "CPU only, no inference is run here"},
        "config": {"demux": args.demux, "labels": args.labels,
                   "read_ids": args.read_ids, "out": args.out},
        "model": "b04_RNA004, shipped in lpryszcz/seqtagger@sha256:c8290e5373c2",
        "n_read_id_list": len(want),
        "n_with_dorado_call": len(lab),
        "n_with_seqtagger_call": len(calls),
        "n_scored_by_both": len(shared),
        "n_classified": len(classified),
        "coverage": round(cov, 5),
        "agreement": round(acc, 5),
        "chance_uniform": 0.25,
        "chance_from_marginals": round(chance, 5),
        "dorado_marginals": {k: v for k, v in sorted(lc.items())},
        "seqtagger_marginals": {k: v for k, v in sorted(cc.items())},
        "note": ("Labels are Dorado's calls, so this is agreement and not "
                 "accuracy. Convention copied from seqtagger_on_drb004.py."),
    }
    Path(args.out).write_text(json.dumps(rec, indent=2))
    print(f"\n  scored by both {len(shared):,}, classified {len(classified):,}")
    print(f"  coverage  {cov:.5f}")
    print(f"  agreement {acc:.5f}   (chance {chance:.5f} from marginals)")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
