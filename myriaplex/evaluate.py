"""Metrics for retrieval: coverage against accuracy, and open-set rejection.

The abstention threshold is a dial, not a setting. Quoting accuracy at one
threshold hides what it cost in coverage, so everything here reports the whole
curve and the paper plots it. Two threshold points are not a curve.
"""

from __future__ import annotations

import numpy as np


def classification_metrics(pred: np.ndarray, true: np.ndarray,
                           kept: np.ndarray) -> dict:
    """Precision, recall and unclassified rate.

    Precision is over the reads that were actually assigned; recall is over all
    reads, so abstaining shows up as lost recall rather than free precision.
    That pairing is the honest way to report a demultiplexer.
    """
    n = int(len(true))
    n_kept = int(kept.sum())
    correct = int((pred[kept] == true[kept]).sum()) if n_kept else 0
    return {
        "n": n,
        "n_assigned": n_kept,
        "n_correct": correct,
        "precision": correct / n_kept if n_kept else float("nan"),
        "recall": correct / n if n else float("nan"),
        "accuracy_on_assigned": correct / n_kept if n_kept else float("nan"),
        "unclassified_rate": 1 - (n_kept / n) if n else float("nan"),
    }


def coverage_accuracy_curve(scores: np.ndarray, pred: np.ndarray,
                            true: np.ndarray, n_points: int = 200) -> list[dict]:
    """Sweep the abstention threshold across the observed score range.

    Thresholds are taken at score quantiles rather than on a uniform grid, so
    the points are spread evenly along the curve instead of bunching wherever
    the scores happen to pile up.
    """
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(pred) == np.asarray(true)
    qs = np.linspace(0, 1, n_points)
    thresholds = np.unique(np.quantile(scores, qs))

    out = []
    for t in thresholds:
        keep = scores >= t
        n_kept = int(keep.sum())
        if n_kept == 0:
            continue
        out.append({
            "threshold": round(float(t), 5),
            "coverage": round(n_kept / len(scores), 5),
            "accuracy": round(float(correct[keep].mean()), 5),
            "recall": round(float(correct[keep].sum() / len(scores)), 5),
        })
    return out


def accuracy_at_coverage(curve: list[dict], coverage: float) -> dict | None:
    """The curve point closest to a target coverage, for a summary table.

    A table needs single numbers, but they are read off the curve rather than
    produced by a threshold chosen to look good.
    """
    if not curve:
        return None
    return min(curve, key=lambda p: abs(p["coverage"] - coverage))


def auroc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """AUROC via the rank sum, for in-index against out-of-index reads.

    This is the C4 number: whether the top score alone separates a read whose
    barcode is in the index from one whose barcode is not.
    """
    pos = np.asarray(scores_pos, dtype=np.float64)
    neg = np.asarray(scores_neg, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, allv.size + 1)
    # Average ranks over ties so a flat score region cannot inflate the result.
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size)
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[: pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def summarise(pred, true, scores, kept, curve) -> dict:
    out = {"at_full_coverage": classification_metrics(pred, true, kept)}
    for cov in (0.99, 0.95, 0.90, 0.75, 0.50):
        p = accuracy_at_coverage(curve, cov)
        if p:
            out[f"at_coverage_{int(cov * 100)}"] = p
    return out
