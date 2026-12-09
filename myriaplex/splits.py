"""The only place in this project that decides how data is split.

Four protocols. `cross_run` is the correct default and the one the paper
reports. `random_read` exists because Phase 7 measures how much it inflates
accuracy, and it can only be reached by naming it, which is the point: it
should be hard to use by accident.

Every split records which runs, labs or chemistries landed on each side, so a
result can be traced back without rerunning anything.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict

import numpy as np

from .io import CHEMISTRIES, Manifest

PROTOCOLS = ("random_read", "cross_run", "cross_lab", "cross_chemistry",
             "named_runs", "paired_protocol")


@dataclass
class Split:
    protocol: str
    seed: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    groups: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def sizes(self) -> dict:
        return {"train": int(self.train.size), "val": int(self.val.size),
                "test": int(self.test.size)}

    def record(self) -> dict:
        """The part that goes into the results JSON."""
        d = {k: v for k, v in asdict(self).items()
             if k not in ("train", "val", "test")}
        d["sizes"] = self.sizes()
        return d

    def __repr__(self) -> str:
        return f"Split({self.protocol}, seed={self.seed}, {self.sizes()})"


def _assign_groups(names: list[str], fracs: tuple[float, float, float],
                   rng: np.random.Generator) -> tuple[dict[str, str], list[str]]:
    """Deal whole groups out to train, val and test.

    Groups are shuffled then filled in order rather than sampled per group, so
    a small number of groups still produces a non-empty test side.

    Two groups is the normal case for a chemistry or lab split: train on one,
    test on the other. There is no third group to spare for validation, so val
    is carved out of the training side by the caller and the compromise is
    recorded rather than hidden.
    """
    order = list(names)
    rng.shuffle(order)
    n = len(order)
    notes: list[str] = []
    if n < 2:
        raise ValueError(
            f"need at least 2 groups to split by group, got {n}: {order}. "
            "Either add groups or use a different protocol, but do not fall "
            "back to a read-level split.")
    if n == 2:
        notes.append(
            f"Only 2 groups ({order[0]}, {order[1]}). One is train and one is "
            "test, and validation is carved from the training side, so val is "
            "not group-disjoint from train. Test still is, which is what the "
            "headline number depends on.")
        return {order[0]: "test", order[1]: "train"}, notes

    n_test = max(1, int(round(fracs[2] * n)))
    n_val = max(1, int(round(fracs[1] * n)))
    if n_test + n_val >= n:
        n_test, n_val = 1, 1
    out = {}
    for g in order[:n_test]:
        out[g] = "test"
    for g in order[n_test:n_test + n_val]:
        out[g] = "val"
    for g in order[n_test + n_val:]:
        out[g] = "train"
    return out, notes


def _by_codes(codes: np.ndarray, names: list[str], fracs, rng, kind: str) -> Split:
    present = [names[c] for c in sorted(set(codes.tolist()))]
    assign, notes = _assign_groups(present, fracs, rng)
    name_to_code = {names[c]: c for c in sorted(set(codes.tolist()))}
    idx = {"train": [], "val": [], "test": []}
    for name, where in assign.items():
        idx[where].append(np.flatnonzero(codes == name_to_code[name]))
    parts = {k: (np.concatenate(v) if v else np.empty(0, dtype=np.int64))
             for k, v in idx.items()}

    # With only two groups there is no group left for validation, so take a
    # slice of the training side. Test stays group-disjoint either way.
    if parts["val"].size == 0 and parts["train"].size:
        val_frac = fracs[1] / max(fracs[0] + fracs[1], 1e-9)
        tr = parts["train"].copy()
        rng.shuffle(tr)
        cut = int(round(val_frac * tr.size))
        parts["val"], parts["train"] = np.sort(tr[:cut]), np.sort(tr[cut:])

    groups = {"kind": kind,
              "train": sorted(g for g, w in assign.items() if w == "train"),
              "val": sorted(g for g, w in assign.items() if w == "val"),
              "test": sorted(g for g, w in assign.items() if w == "test")}
    return Split(protocol="", seed=0, train=parts["train"], val=parts["val"],
                 test=parts["test"], groups=groups, notes=notes)


def _paired_protocol(manifest: Manifest, pool: np.ndarray, seed: int,
                     runs: dict, fracs, rng, notes: list) -> Split:
    """Both evaluation protocols against one trained model. This is C5.

    The claim is that a read-level split reports an accuracy the method does not
    have, because reads from a run appear on both sides and the encoder can lean
    on whatever is idiosyncratic to that flow cell. Demonstrating it with two
    separately trained models leaves the difference open to being a training
    fluctuation. Training once and evaluating two ways removes that objection
    entirely: the weights are identical, so the only thing that differs is which
    reads the number is computed over.

    val   held-out reads drawn from the training runs. This is the inflated
          estimate, the number a read-level split would report.
    test  whole runs the encoder never saw. This is the defensible estimate.

    The gap between them is the inflation, measured on one model.
    """
    idx = {name: i for i, name in enumerate(manifest.runs)}
    for part in ("train", "test"):
        missing = [r for r in runs.get(part, []) if r not in idx]
        if missing:
            raise ValueError(f"{part} names runs not in the manifest: {missing}")
    if set(runs.get("train", [])) & set(runs.get("test", [])):
        raise ValueError("a run appears in both train and test, which would "
                         "make the held-out estimate meaningless")

    tr_codes = [idx[r] for r in runs["train"]]
    te_codes = [idx[r] for r in runs["test"]]
    in_train_runs = pool[np.isin(manifest.run_code[pool], tr_codes)]
    test_rows = pool[np.isin(manifest.run_code[pool], te_codes)]

    order = in_train_runs.copy()
    rng.shuffle(order)
    n_val = int(round(fracs[1] * order.size))
    val_rows, train_rows = order[:n_val], order[n_val:]

    notes.append(f"train: {', '.join(runs['train'])}, read level, "
                 f"{train_rows.size:,} reads")
    notes.append(f"val: held-out READS from the same runs, {val_rows.size:,}. "
                 f"This is the inflated estimate a read-level split reports, "
                 f"not a defensible one.")
    notes.append(f"test: {', '.join(runs['test'])}, whole held-out runs, "
                 f"{test_rows.size:,} reads. This is the defensible estimate.")
    notes.append("Both numbers come from the same weights, so the difference "
                 "cannot be a training fluctuation.")

    return Split("paired_protocol", seed, np.sort(train_rows), np.sort(val_rows),
                 np.sort(test_rows),
                 groups={"kind": "read within run, plus held-out runs",
                         "assignment": {k: list(v) for k, v in runs.items()}},
                 notes=notes)


def _named_runs(manifest: Manifest, pool: np.ndarray, seed: int,
                runs: dict, notes: list) -> Split:
    """Assign whole sequencing runs to train, val and test by name.

    Drawing runs at random is fine when they are interchangeable. These are
    not. Each barcode range was sequenced once per replicate, so a run carries
    both a flow cell and a vocabulary, and a random draw can hand test a run
    whose barcodes never appear in training. That has already happened once in
    this project and produced an accuracy of zero.

    Naming the runs also makes honest tuning possible. With val and test on
    different flow cells from each other and from train, a hyperparameter
    chosen on val has not seen the run it will be judged on.
    """
    idx = {name: i for i, name in enumerate(manifest.runs)}
    parts = {}
    for part in ("train", "val", "test"):
        want = list(runs.get(part, []))
        missing = [r for r in want if r not in idx]
        if missing:
            raise ValueError(f"{part} names runs not in the manifest: {missing}. "
                             f"Available: {list(manifest.runs)}")
        codes = [idx[r] for r in want]
        parts[part] = pool[np.isin(manifest.run_code[pool], codes)] if codes \
            else np.array([], dtype=np.int64)
        notes.append(f"{part}: {', '.join(want) if want else 'empty'} "
                     f"({parts[part].size:,} labelled reads)")

    overlap = set(runs.get("train", [])) & (set(runs.get("val", []))
                                            | set(runs.get("test", [])))
    if overlap:
        raise ValueError(f"runs appear on both sides of the split: {sorted(overlap)}")
    if set(runs.get("val", [])) & set(runs.get("test", [])):
        raise ValueError("val and test name the same run, so tuning would be "
                         "done on the reporting set")

    sp = Split("named_runs", seed, parts["train"], parts["val"], parts["test"],
               groups={"kind": "run", "assignment": {k: list(v) for k, v in runs.items()}},
               notes=notes)

    for part in ("val", "test"):
        seen = set(manifest.barcode_code[sp.train].tolist())
        unseen = set(manifest.barcode_code[getattr(sp, part)].tolist()) - seen
        if unseen:
            sp.notes.append(
                f"{len(unseen)} barcode(s) in {part} never appear in train. "
                f"Intended for the enrolment claim, a mistake for anything else.")
    return sp


def make_split(manifest: Manifest, protocol: str, seed: int,
               fracs: tuple[float, float, float] = (0.7, 0.15, 0.15),
               labelled_only: bool = True, runs: dict | None = None) -> Split:
    """Build a split. `protocol` is required and must be named explicitly."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}, expected one of {PROTOCOLS}")
    rng = np.random.default_rng(seed)
    notes = []

    pool = np.arange(len(manifest), dtype=np.int64)
    if labelled_only:
        pool = pool[manifest.barcode_code[pool] >= 0]
        if pool.size == 0:
            raise ValueError(
                "no labelled reads in this manifest. Every read has "
                "barcode_code -1, so there is nothing to train or test on.")
    sub = manifest.subset(pool)

    if protocol == "random_read":
        notes.append("Read-level split. Reads from one run appear on both "
                     "sides, which inflates accuracy. Phase 7 only.")
        order = pool.copy()
        rng.shuffle(order)
        n = order.size
        n_tr = int(fracs[0] * n)
        n_va = int(fracs[1] * n)
        sp = Split(protocol, seed, order[:n_tr], order[n_tr:n_tr + n_va],
                   order[n_tr + n_va:], groups={"kind": "read"}, notes=notes)
        return sp

    if protocol == "paired_protocol":
        if not runs:
            raise ValueError("paired_protocol needs runs={'train': [...], "
                             "'test': [...]}")
        return _paired_protocol(manifest, pool, seed, runs, fracs, rng, notes)

    if protocol == "named_runs":
        if not runs:
            raise ValueError(
                "named_runs needs runs={'train': [...], 'val': [...], "
                "'test': [...]}, because the whole point of it is that the "
                "assignment is stated rather than drawn.")
        return _named_runs(manifest, pool, seed, runs, notes)

    if protocol == "cross_run":
        inner = _by_codes(sub.run_code, manifest.runs, fracs, rng, "run")
    elif protocol == "cross_lab":
        inner = _by_codes(sub.lab_code, manifest.labs, fracs, rng, "lab")
    else:
        inner = _by_codes(sub.chem_code, list(CHEMISTRIES), fracs, rng, "chemistry")

    # `inner` indexes into the labelled pool; map back to manifest rows.
    sp = Split(protocol, seed, pool[inner.train], pool[inner.val],
               pool[inner.test], groups=inner.groups, notes=notes + inner.notes)

    train_bc = set(manifest.barcode_code[sp.train].tolist())
    test_bc = set(manifest.barcode_code[sp.test].tolist())
    unseen = test_bc - train_bc
    if unseen:
        sp.notes.append(
            f"{len(unseen)} barcode(s) appear in test but not in train. For a "
            "closed-set claim this is a problem; for the enrolment and "
            "open-set claims it is the point.")
    return sp


def holdout_barcodes(manifest: Manifest, n_holdout: int, seed: int) -> dict:
    """Reserve whole barcode classes for the enrolment claim (C3).

    Returns row indices for the barcodes kept in training and the ones held
    out entirely, to be enrolled later at inference time.
    """
    rng = np.random.default_rng(seed)
    codes = np.unique(manifest.barcode_code[manifest.barcode_code >= 0])
    if n_holdout >= codes.size:
        raise ValueError(f"cannot hold out {n_holdout} of {codes.size} barcodes")
    held = rng.choice(codes, size=n_holdout, replace=False)
    held_set = set(held.tolist())
    is_held = np.isin(manifest.barcode_code, list(held_set))
    return {"seen_rows": np.flatnonzero(~is_held & (manifest.barcode_code >= 0)),
            "held_rows": np.flatnonzero(is_held),
            "held_barcodes": sorted(manifest.barcodes[c] for c in held_set),
            "seed": seed}


def save_split(split: Split, path: str) -> None:
    np.savez_compressed(path, train=split.train, val=split.val, test=split.test)
    with open(path.replace(".npz", ".json"), "w") as fh:
        json.dump(split.record(), fh, indent=2)
