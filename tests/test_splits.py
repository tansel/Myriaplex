#!/usr/bin/env python3
"""Checks on the one module that decides how data is split.

The point of these is group disjointness. If a run leaks across the train and
test boundary the accuracy goes up and the result is wrong, which is the exact
failure C5 is about, so it is worth catching here rather than in a figure.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from myriaplex.io import Manifest  # noqa: E402
from myriaplex.splits import holdout_barcodes, make_split  # noqa: E402


def fake_manifest(n_runs=5, n_labs=3, n_chem=2, n_barcodes=8, per_group=40):
    """A manifest with known structure and no signal behind it."""
    rid, runs, labs, chems, bcs = [], [], [], [], []
    for r in range(n_runs):
        for i in range(per_group):
            rid.append(f"read_{r}_{i}")
            runs.append(r)
            labs.append(r % n_labs)
            chems.append(r % n_chem)
            bcs.append(i % n_barcodes)
    m = Manifest(
        files=["fake.slow5"], formats=["slow5"],
        barcodes=[f"BC{i}" for i in range(n_barcodes)],
        runs=[f"run{i}" for i in range(n_runs)],
        labs=[f"lab{i}" for i in range(n_labs)],
    )
    n = len(rid)
    m.read_id = np.array(rid, dtype="S48")
    m.file_idx = np.zeros(n, dtype=np.int32)
    m.locator = np.arange(n, dtype=np.int64)
    m.barcode_code = np.array(bcs, dtype=np.int32)
    m.run_code = np.array(runs, dtype=np.int16)
    m.lab_code = np.array(labs, dtype=np.int8)
    m.chem_code = np.array(chems, dtype=np.int8)
    m.n_samples = np.full(n, 5000, dtype=np.int32)
    return m


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    return bool(cond)


def main():
    ok = True
    m = fake_manifest()

    print("cross_run: no run on both sides")
    sp = make_split(m, "cross_run", seed=0)
    tr_runs = set(m.run_code[sp.train].tolist())
    te_runs = set(m.run_code[sp.test].tolist())
    va_runs = set(m.run_code[sp.val].tolist())
    ok &= check("train and test share no run", not (tr_runs & te_runs))
    ok &= check("train and val share no run", not (tr_runs & va_runs))
    ok &= check("val and test share no run", not (va_runs & te_runs))
    ok &= check("every read used once",
                sp.train.size + sp.val.size + sp.test.size == len(m))
    ok &= check("no read in two splits",
                len(set(sp.train) | set(sp.val) | set(sp.test)) == len(m))

    print("cross_lab: no lab on both sides")
    sp = make_split(m, "cross_lab", seed=0)
    ok &= check("train and test share no lab",
                not (set(m.lab_code[sp.train].tolist())
                     & set(m.lab_code[sp.test].tolist())))

    print("cross_chemistry: two groups, test stays disjoint")
    sp = make_split(m, "cross_chemistry", seed=0)
    ok &= check("train and test share no chemistry",
                not (set(m.chem_code[sp.train].tolist())
                     & set(m.chem_code[sp.test].tolist())))
    ok &= check("val is non-empty", sp.val.size > 0)
    ok &= check("the val compromise is recorded",
                any("validation is carved" in n or "val is" in n for n in sp.notes))

    print("random_read: reads leak by design, and it says so")
    sp = make_split(m, "random_read", seed=0)
    ok &= check("runs appear on both sides",
                bool(set(m.run_code[sp.train].tolist())
                     & set(m.run_code[sp.test].tolist())))
    ok &= check("the inflation is flagged in notes",
                any("inflates" in n for n in sp.notes))

    print("seeds")
    a = make_split(m, "cross_run", seed=1)
    b = make_split(m, "cross_run", seed=1)
    c = make_split(m, "cross_run", seed=2)
    ok &= check("same seed gives the same split",
                np.array_equal(a.test, b.test))
    ok &= check("a different seed gives a different split",
                not np.array_equal(a.test, c.test))

    print("guards")
    single = fake_manifest(n_runs=1)
    try:
        make_split(single, "cross_run", seed=0)
        ok &= check("one run is refused", False)
    except ValueError as e:
        ok &= check("one run is refused", "at least 2 groups" in str(e))

    unlabelled = fake_manifest()
    unlabelled.barcode_code = np.full(len(unlabelled), -1, dtype=np.int32)
    try:
        make_split(unlabelled, "cross_run", seed=0)
        ok &= check("unlabelled data is refused", False)
    except ValueError as e:
        ok &= check("unlabelled data is refused", "no labelled reads" in str(e))

    try:
        make_split(m, "train_test_split", seed=0)
        ok &= check("an unknown protocol is refused", False)
    except ValueError:
        ok &= check("an unknown protocol is refused", True)

    print("barcode holdout for enrolment")
    h = holdout_barcodes(m, n_holdout=3, seed=0)
    held_codes = {m.barcodes.index(b) for b in h["held_barcodes"]}
    ok &= check("held barcodes absent from the seen rows",
                not (set(m.barcode_code[h["seen_rows"]].tolist()) & held_codes))
    ok &= check("held rows carry only held barcodes",
                set(m.barcode_code[h["held_rows"]].tolist()) == held_codes)

    print("\n" + ("all checks passed" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
