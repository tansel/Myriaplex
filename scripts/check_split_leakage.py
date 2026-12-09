#!/usr/bin/env python3
"""Does any record score itself on data it trained or indexed on?

Two failure modes, both of which have already happened once in this project:

  run overlap    a record whose reference runs and query runs share a run. The
                 whole paper rests on cross-run evaluation, so this is fatal
                 wherever it appears.
  train scoring  a headline accuracy taken from the training split. Figure 3
                 did exactly this for its classifier arm and the comparison was
                 invalid for it.

Exit code is non-zero if anything is found, so this can gate a submission.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=os.path.join(ROOT, "results", "*.json"))
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    print(f"checking {len(files)} records\n")
    problems = []
    declared_within = []

    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue  # a few records are bare lists of per-read rows
        name = os.path.basename(f)

        ref, qry = d.get("reference_runs"), d.get("query_runs")
        if isinstance(ref, list) and isinstance(qry, list) and ref and qry:
            overlap = set(ref) & set(qry)
            # A record that declares cross_run False is not hiding anything.
            # Simulated data has one synthetic run by construction, so the
            # overlap is unavoidable there and the record says so.
            declared = d.get("cross_run") is False
            if overlap and not declared:
                problems.append((name, f"reference and query share {sorted(overlap)} "
                                       f"and cross_run is not declared False"))
            elif overlap:
                declared_within.append((name, sorted(overlap)))

        s = d.get("split") or {}
        g = s.get("groups") or {}
        tr, te = g.get("train"), g.get("test")
        if isinstance(tr, list) and isinstance(te, list) and tr and te:
            overlap = set(tr) & set(te)
            if overlap:
                problems.append((name, f"train and test share {sorted(overlap)}"))

        # A headline number that equals a training number, the Figure 3 bug.
        flat = dict(walk(d))
        heads = {k: v for k, v in flat.items()
                 if k.endswith("headline_accuracy") and isinstance(v, (int, float))}
        trains = {k: v for k, v in flat.items()
                  if ("train_acc" in k or "final_train" in k)
                  and isinstance(v, (int, float))}
        for hk, hv in heads.items():
            stem = hk.rsplit("/", 1)[0]
            for tk, tv in trains.items():
                if tk.rsplit("/", 1)[0] == stem and hv == tv:
                    problems.append((name, f"{hk} equals {tk} ({hv}), "
                                           f"headline may be a training number"))

    if declared_within:
        print(f"{len(declared_within)} records evaluate within a single run and "
              f"say so (cross_run: false). Not leakage, but no number from these "
              f"is comparable to a cross-run figure:")
        for n, o in sorted(declared_within):
            print(f"  {n}  ({', '.join(o)})")
        print()

    if problems:
        print(f"FOUND {len(problems)} problems:\n")
        by_file = {}
        for n, msg in problems:
            by_file.setdefault(n, []).append(msg)
        for n, msgs in sorted(by_file.items()):
            print(f"  {n}")
            for m in sorted(set(msgs)):
                print(f"      {m}")
        sys.exit(1)

    print("No run overlap and no headline number equal to a training number.")


if __name__ == "__main__":
    main()
