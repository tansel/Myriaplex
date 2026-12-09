"""A downloaded checkpoint must not be able to run code.

Models are distributed, so `myriaplex demux` will be pointed at files users did
not create. `torch.load` unpickles by default, which makes loading equivalent to
executing, and that is the single most likely way this package could harm
someone. These tests pin the restricted loader in place so a later edit cannot
quietly reopen it.
"""
from __future__ import annotations

import pathlib
import re

import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _good_checkpoint(path):
    """The shape this project actually writes: tensors, dicts, a list."""
    torch.save({"encoder": {"stem.0.weight": torch.zeros(2, 1, 3)},
                "head": {"weight": torch.zeros(2, 2)},
                "model_cfg": {"embed_dim": 192, "stem_channels": 128},
                "head_cfg": {"n_classes": 2},
                "barcodes": ["bc01", "bc02"]}, path)


class _Exploit:
    """Stands in for a malicious payload; reduces to a call on unpickling."""
    def __reduce__(self):
        return (eval, ("__import__('os').environ.setdefault('MX_PWNED','1')",))


def test_the_cli_does_not_unpickle_checkpoints():
    # The imported module, so this checks an installed package as well as a
    # checkout.
    import myriaplex.cli
    src = pathlib.Path(myriaplex.cli.__file__).read_text()
    loads = re.findall(r"torch\.load\([^)]*\)", src, re.S)
    assert loads, "cli.py no longer loads a checkpoint; update this test"
    for call in loads:
        assert "weights_only=True" in call, (
            f"unsafe checkpoint load in cli.py: {call}")
        assert "weights_only=False" not in call


def test_a_normal_checkpoint_still_loads(tmp_path):
    p = tmp_path / "ok.pt"
    _good_checkpoint(p)
    ck = torch.load(p, map_location="cpu", weights_only=True)
    assert set(ck) == {"encoder", "head", "model_cfg", "head_cfg", "barcodes"}
    assert ck["barcodes"] == ["bc01", "bc02"]
    assert ck["model_cfg"]["embed_dim"] == 192


def test_a_hostile_checkpoint_is_refused(tmp_path, monkeypatch):
    """The payload runs under the permissive loader and not under ours."""
    p = tmp_path / "evil.pt"
    torch.save({"encoder": _Exploit()}, p)

    monkeypatch.delenv("MX_PWNED", raising=False)
    with pytest.raises(Exception):
        torch.load(p, map_location="cpu", weights_only=True)
    import os
    assert os.environ.get("MX_PWNED") is None, (
        "the restricted loader executed the payload")


def test_the_cli_reports_a_refusal_rather_than_a_traceback(tmp_path):
    from myriaplex.cli import _load_encoder
    p = tmp_path / "evil.pt"
    torch.save({"encoder": _Exploit()}, p)
    with pytest.raises(SystemExit) as e:
        _load_encoder(str(p), "cpu")
    assert "safely" in str(e.value).lower()
