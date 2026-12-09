"""Reading the same data with many workers must give the same answer as one.

WindowDataset opens its file handles lazily so that each dataloader worker gets
its own set after forking. Inheriting one set and sharing it across processes
corrupts reads silently: the data still arrives and is still the right shape, it
is simply wrong, which is the worst way for this to fail. These tests pin that
behaviour down, because it is a property of how the class is written rather than
anything the type system enforces.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from myriaplex.io import WindowDataset, make_loader   # noqa: E402

def _synthetic_manifest(tmp_path, n_reads=48, n_samples=4096):
    """Build a tiny ASCII slow5 and a manifest over it.

    Using real data would mean these tests only run on the machines that hold
    it, and a test that always skips is not coverage. slow5 is plain text, so a
    small one can be written here and the concurrency behaviour exercised
    anywhere, including on a machine that has never seen a sequencer.
    """
    import numpy as np
    from myriaplex.io import build_manifest

    rng = np.random.default_rng(0)
    f = tmp_path / "synthetic.slow5"
    with open(f, "w") as fh:
        fh.write("#slow5_version\t0.2.0\n")
        fh.write("@num_read_groups\t1\n")
        fh.write("#char*\tuint32_t\tdouble\tdouble\tdouble\tdouble\t"
                 "uint64_t\tint16_t*\n")
        fh.write("#read_id\tread_group\tdigitisation\toffset\trange\t"
                 "sampling_rate\tlen_raw_signal\traw_signal\n")
        for i in range(n_reads):
            # a distinct constant per read, so a mixed-up handle is obvious
            sig = np.full(n_samples, 100 + i, dtype=np.int16)
            fh.write(f"read{i:04d}!bc{i % 4 + 1:02d}\t0\t8192.0\t0.0\t"
                     f"1467.6\t4000.0\t{n_samples}\t"
                     + ",".join(str(int(x)) for x in sig) + "\n")
    man, _ = build_manifest([{"path": str(f), "lab": "test",
                              "chemistry": "RNA004", "run_id": "synthetic"}],
                            verbose=False)
    return man


def _drain(man, rows, workers):
    ds = WindowDataset(man, rows=rows, window=2048, skip=0)
    dl = make_loader(ds, batch_size=16, num_workers=workers, shuffle=False)
    sig, lab, row = [], [], []
    for b in dl:
        sig.append(b["signal"].clone()); lab.append(b["barcode_label"].clone())
        row.append(b["row"].clone())
    return (torch.cat(sig), torch.cat(lab), torch.cat(row))


def test_handles_are_not_opened_before_forking(tmp_path):
    """A handle opened in the parent would be inherited by every worker."""
    man = _synthetic_manifest(tmp_path)
    ds = WindowDataset(man, rows=np.arange(4), window=2048, skip=0)
    assert getattr(ds, "_handles", {}) == {}, (
        "WindowDataset opened a file in __init__; workers would share it")


def test_many_workers_read_what_one_worker_reads(tmp_path):
    man = _synthetic_manifest(tmp_path)
    rows = np.arange(min(64, len(man)))
    one = _drain(man, rows, 0)
    many = _drain(man, rows, 4)
    assert torch.equal(one[2], many[2]), "worker count changed the read order"
    assert torch.equal(one[1], many[1]), "worker count changed the labels"
    assert torch.equal(one[0], many[0]), (
        "worker count changed the signal: handles are being shared")


def test_every_requested_read_arrives_exactly_once(tmp_path):
    man = _synthetic_manifest(tmp_path)
    rows = np.arange(min(64, len(man)))
    _, _, got = _drain(man, rows, 4)
    got = np.sort(got.numpy())
    assert got.size == rows.size, "a read was dropped or duplicated"
    assert np.array_equal(got, np.sort(rows))
