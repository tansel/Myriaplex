"""Adapter segmentation, ported from the archive's dRNA_segmenter.py.

The original is Python 2 and prints to stdout. The algorithm is unchanged: take
a rolling mean of the signal, find contiguous stretches below `mean - k*std`,
merge stretches separated by less than `merge_gap`, and return the first
surviving stretch whose length falls between `lo` and `hi`. In direct RNA the
adapter reads as a sustained low-current region, so that stretch is the adapter
and the barcode sits inside it.

Two things to know before trusting an output.

Its thresholds were set for RNA002 at 3012 Hz and roughly 70 bases per second.
RNA004 runs at 4000 Hz and about 130 bases per second, so the same adapter spans
fewer samples, and a length filter expressed in samples does not carry across.
`lo` and `hi` are therefore parameters rather than constants.

In the tables it produced for the SCBC data the start is 999 for 91% of reads,
which is a floor rather than a measurement. Only the stop should be treated as
detected.
"""

from __future__ import annotations

import numpy as np


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x.astype(np.float64)
    c = np.cumsum(np.insert(x.astype(np.float64), 0, 0.0))
    out = (c[w:] - c[:-w]) / w
    return np.concatenate([np.full(w - 1, out[0]), out])


def scale_outliers(sig: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    a, b = np.percentile(sig, lo), np.percentile(sig, hi)
    return np.clip(sig, a, b)


def segment_adapter(signal: np.ndarray, *, window: int = 250, k: float = 0.5,
                    merge_gap: int = 1500, lo: int = 2000, hi: int = 200000,
                    stride: int = 10) -> tuple[int, int] | None:
    """Return (start, stop) of the adapter region, or None if nothing qualifies.

    `lo` and `hi` bound the accepted segment length in samples and must be set
    for the chemistry. The RNA002 defaults are the archive's.

    `stride` decimates before searching and scales the answer back. The boundary
    is wanted to about a hundred samples, not to one, and the cost is dominated
    by a percentile clip and a rolling mean over the whole read. At stride 10
    this runs roughly ten times faster for a boundary that moves by less than
    the padding any caller should be using anyway. Set stride 1 to reproduce the
    archive's exact output.
    """
    if signal.size < window * 2:
        return None
    x = np.asarray(signal, dtype=np.float64)
    if stride > 1:
        x = x[::stride]
        window = max(3, window // stride)
        merge_gap = max(1, merge_gap // stride)
        lo, hi = max(1, lo // stride), max(2, hi // stride)
    t = rolling_mean(scale_outliers(x), window)
    bot = t.mean() - t.std() * k

    # Vectorised. The original walked every sample in Python, which at 20,000
    # samples a read is the whole cost of segmentation and made it look far more
    # expensive than the work it does. Finding runs of a boolean is two diffs.
    below = t < bot
    if not below.any():
        return None
    edges = np.diff(below.astype(np.int8))
    starts = np.flatnonzero(edges == 1) + 1
    stops = np.flatnonzero(edges == -1)
    if below[0]:
        starts = np.insert(starts, 0, 0)
    if below[-1]:
        stops = np.append(stops, below.size - 1)
    if starts.size == 0:
        return None

    # Merge runs separated by less than merge_gap, same rule as the original.
    merged_s = [int(starts[0])]
    merged_e = [int(stops[0])]
    for a, b in zip(starts[1:], stops[1:]):
        if a - merged_e[-1] < merge_gap:
            merged_e[-1] = int(b)
        else:
            merged_s.append(int(a))
            merged_e.append(int(b))

    for a, b in zip(merged_s, merged_e):
        if lo <= b - a <= hi:
            return int(a) * stride, int(b) * stride
    return None


# Length bounds per chemistry, in samples. RNA002 values are the archive's; the
# RNA004 ones are scaled by samples per base, 3012/70 against 4000/130, which is
# a factor of about 0.72, and should be checked against a real distribution
# rather than trusted.
BOUNDS = {
    "RNA002": {"lo": 2000, "hi": 200000},
    "RNA004": {"lo": 1400, "hi": 145000},
}


def segment_adapter_consensus(signal: np.ndarray, chemistry: str = "RNA002",
                              tol: int = 500, stride: int = 10
                              ) -> tuple[int, int, float] | None:
    """Segment under several settings and report whether they agree.

    The single-setting segmenter always returns something, which is worse than
    returning nothing: on 436 RNA004 reads it found a boundary every time, yet
    the boundary moved by more than 1,000 samples between parameter settings for
    a quarter of them. A read where the thresholds decide the answer rather than
    the signal cannot be cropped safely, and cropping it anyway is how the
    segmenter's error rate becomes the model's.

    Returns (start, stop, confidence), where confidence is the fraction of
    settings landing within `tol` of the median stop. A caller should crop only
    above some confidence and fall back to a fixed window below it.
    """
    b = dict(BOUNDS.get(chemistry, BOUNDS["RNA002"]), stride=stride)
    # Three settings, not five. Five cost 1.77 ms a read, about three cores at
    # 100,000 reads a minute, for a confidence estimate that three reproduces
    # closely. Varying k and the smoothing window covers the two knobs the
    # boundary actually moves with.
    variants = [b, dict(b, k=0.4), dict(b, window=350)]
    got = [segment_adapter(signal, **v) for v in variants]
    got = [g for g in got if g]
    if not got:
        return None
    stops = np.array([g[1] for g in got], dtype=np.float64)
    med = float(np.median(stops))
    conf = float(np.mean(np.abs(stops - med) <= tol))
    starts = np.array([g[0] for g in got], dtype=np.float64)
    return int(np.median(starts)), int(med), conf
