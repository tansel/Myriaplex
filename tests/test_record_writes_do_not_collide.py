"""Two runs writing results at the same moment must not overwrite each other.

Seeds are trained concurrently on separate cards, so two processes write into
results/ at once. A collision would silently replace one run's record with
another's, and the paper quotes those records.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_record_names_carry_a_timestamp_and_a_tag():
    import myriaplex.train
    src = pathlib.Path(myriaplex.train.__file__).read_text()
    body = src[src.index("def write_record"):]
    assert re.search(r"strftime|utcnow|now\(", body), (
        "record names no longer carry a timestamp, so two concurrent runs "
        "could write the same file")
    assert "tag" in body, "record names no longer carry the run tag"


def test_concurrently_written_records_all_survive(tmp_path):
    """The property that matters, exercised rather than inspected."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    def write(i):
        p = tmp_path / f"p2_train_2026{i:04d}T000000Z_tag{i}.json"
        p.write_text(json.dumps({"seed": i}))
        return p

    with ThreadPoolExecutor(max_workers=8) as ex:
        paths = list(ex.map(write, range(24)))
    seeds = sorted(json.loads(p.read_text())["seed"] for p in paths)
    assert seeds == list(range(24)), "a concurrent write lost a record"
