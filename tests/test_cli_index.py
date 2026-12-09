"""The index must survive a round trip, because the paper claims barcodes are
reference data. Data you cannot save, reload, extend and shrink is not data."""

import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from myriaplex.index import ReferenceIndex


def _idx(dim=16, names=("bc1", "bc2", "bc3"), seed=0):
    rng = np.random.default_rng(seed)
    idx = ReferenceIndex(dim)
    for n in names:
        idx.enrol(n, rng.normal(size=(7, dim)).astype(np.float32))
    return idx


def test_round_trip_preserves_scores():
    idx = _idx()
    q = np.random.default_rng(1).normal(size=(5, 16)).astype(np.float32)
    before, _ = idx.search(q, top_k=1)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "i.npz")
        idx.save(p, meta={"checkpoint": "x.pt"})
        back = ReferenceIndex.load(p)
        after, _ = back.search(q, top_k=1)
    assert back.names == idx.names
    assert back.embed_dim == idx.embed_dim
    assert np.allclose(before, after), "scores changed across a save and load"


def test_meta_is_kept():
    idx = _idx()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "i.npz")
        idx.save(p, meta={"checkpoint": "abc.pt", "window": 8192})
        back = ReferenceIndex.load(p)
    assert back.meta["checkpoint"] == "abc.pt"
    assert back.meta["window"] == 8192


def test_add_and_drop_change_the_vocabulary_only():
    idx = _idx()
    dim = idx.embed_dim
    rng = np.random.default_rng(2)
    idx.enrol("bc4", rng.normal(size=(4, dim)).astype(np.float32))
    assert len(idx) == 4 and idx.matrix.shape == (4, dim)
    idx.drop("bc2")
    assert len(idx) == 3 and "bc2" not in idx.names
    assert idx.matrix.shape == (3, dim)


def test_cli_help_runs():
    r = subprocess.run([sys.executable, "-m", "myriaplex.cli", "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0
    assert "without retraining" in r.stdout
