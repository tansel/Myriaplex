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


# Indexes are now distributed with the trained models, so opening one must not
# be able to run code, the same guarantee the checkpoint loader gives.

class _Exploit:
    def __reduce__(self):
        return (eval, ("__import__('os').environ.setdefault('MX_IDX_PWNED','1')",))


def _legacy_index(path, payload=None):
    """The pre-December 2026 layout: names and meta as object arrays."""
    import json
    names = np.array(["bc1", "bc2"] if payload is None else [payload, "bc2"],
                     dtype=object)
    np.savez_compressed(path, names=names,
                        matrix=np.eye(2, 4, dtype=np.float32),
                        embed_dim=np.int32(4),
                        n_enrolled=np.array([1, 1], dtype=np.int64),
                        meta=np.array(json.dumps({"window": 8192}), dtype=object))


def test_saved_index_opens_without_pickle():
    idx = _idx()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "i.npz")
        idx.save(p, meta={"window": 4096})
        z = np.load(p, allow_pickle=False)
        assert [str(n) for n in z["names"]] == idx.names
        assert "4096" in str(z["meta"])


def test_legacy_index_is_refused_and_runs_nothing():
    os.environ.pop("MX_IDX_PWNED", None)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "old.npz")
        _legacy_index(p, payload=_Exploit())
        try:
            ReferenceIndex.load(p)
        except ValueError as e:
            assert "index upgrade" in str(e)
        else:
            raise AssertionError("an object-array index loaded without trust")
    assert "MX_IDX_PWNED" not in os.environ


def test_upgrade_converts_a_trusted_legacy_index():
    with tempfile.TemporaryDirectory() as d:
        old, new = os.path.join(d, "old.npz"), os.path.join(d, "new.npz")
        _legacy_index(old)
        r = subprocess.run([sys.executable, "-m", "myriaplex.cli", "index",
                            "upgrade", "--index", old, "--out", new],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        back = ReferenceIndex.load(new)
    assert back.names == ["bc1", "bc2"] and back.meta["window"] == 8192


def test_demux_takes_the_window_from_the_index():
    from argparse import Namespace
    from myriaplex.cli import _window_from_index
    idx = _idx()
    idx.meta = {"window": 8192, "skip": 500}
    a = Namespace(window=None, skip=None)
    _window_from_index(a, idx)
    assert (a.window, a.skip) == (8192, 500)
    a = Namespace(window=4096, skip=None)
    _window_from_index(a, idx)
    assert (a.window, a.skip) == (4096, 500)


def test_every_option_has_help():
    import argparse
    from myriaplex import cli
    captured = []
    real = argparse.ArgumentParser.add_argument

    def spy(self, *args, **kw):
        if args and args[0].startswith("--") and args[0] != "--help":
            captured.append((args[0], kw.get("help")))
        return real(self, *args, **kw)

    argparse.ArgumentParser.add_argument = spy
    argparse._ArgumentGroup.add_argument = spy
    try:
        try:
            cli.main(["--help"])
        except SystemExit:
            pass
    finally:
        argparse.ArgumentParser.add_argument = real
        argparse._ArgumentGroup.add_argument = real
    missing = sorted({o for o, h in captured if not h and o != "--version"})
    assert not missing, f"options without help text: {missing}"
