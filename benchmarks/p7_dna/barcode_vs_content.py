"""Does the DNA encoder read the barcode, or the plasmid behind it?

The window is 8,192 samples, about 650 bases at R10.4.1, while the barcode is
24 nt or roughly 300 samples. Most of what the encoder sees is not barcode, and
in this library each barcode was meant to carry one distinctive plasmid, so
barcode identity and insert identity are confounded by design. An encoder could
identify the construct and never read the barcode.

S6b tested this by starting the window past the barcode, which showed the insert
alone separates the vocabulary far worse (EER 0.2260 and 0.2103 against 0.0024). That bounds
the insert's power but does not say what the encoder does when it can see both.

This dataset answers it directly, because the plate is not loaded the way the
release says. For 1.98% of confident reads the barcode and the insert disagree,
stable to a third decimal across three flow cells, which is library preparation
rather than basecalling error. Eight wells carry a foreign insert at rates from
4% to 93%. That gives two controls the design never intended:

  A  same insert, different barcode. One construct appears under up to five
     barcodes. If the encoder tracks content it must collapse these together.
  B  same barcode, different insert. One well contains up to three constructs.
     If the encoder tracks content its call must change with the construct.

Both are scored against the well the read came from, which is the barcode that
was ligated to it. Dorado's call supplies that, being the only read of the
barcode sequence available; the cross-flow-cell stability above is what makes it
trustworthy here.

A caution this experiment also establishes, and the reason it matters beyond
leakage: alignment to the plasmid references does NOT yield independent barcode
labels. It yields the construct. Scoring a demultiplexer against the construct
charges it for every mis-plated read, so "accuracy against plasmid identity" is
a measure of how well the plate was loaded, not of how well a barcode was read.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from myriaplex.provenance import git_commit                     # noqa: E402

UNSET = {"unclassified", "", "none", "NA"}




def load_labels(path: str, min_margin: float):
    """read_id -> (insert from alignment, barcode from Dorado)."""
    out = {}
    with gzip.open(path, "rt") as fh:
        h = fh.readline().rstrip("\n").split("\t")
        i_id, i_al, i_do, i_mg = (h.index(x) for x in
                                  ("read_id", "aligned_barcode", "dorado_barcode", "margin"))
        for line in fh:
            p = line.rstrip("\n").split("\t")
            try:
                mg = float(p[i_mg])
            except (ValueError, IndexError):
                continue
            if mg < min_margin or not p[i_al] or p[i_do] in UNSET:
                continue
            out[p[i_id]] = (p[i_al], p[i_do])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True, help="labels tsv.gz for the scored flow cell")
    ap.add_argument("--extra-truth", nargs="*", default=[],
                    help="other flow cells, used only for the stability check")
    ap.add_argument("--predictions", required=True,
                    help="a score record with a per_read block, from the model "
                         "trained on Dorado's calls")
    ap.add_argument("--min-margin", type=float, default=0.10)
    ap.add_argument("--min-group", type=int, default=150)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lab = load_labels(a.truth, a.min_margin)
    d = json.load(open(a.predictions))
    pred = {r["read_id"]: r["pred"] for r in d["per_read"]}
    seen = {r: v for r, v in lab.items() if r in pred}
    print(f"  {len(seen):,} scored reads carry a confident insert call")

    mism = sum(1 for ins, bc in lab.values() if ins != bc)
    print(f"  barcode and insert disagree on {mism/len(lab):.5f} of confident reads")

    # per-well foreign-insert rate, and its stability across flow cells
    def rates(path):
        L = load_labels(path, a.min_margin) if path != a.truth else lab
        tot, bad = Counter(), Counter()
        for ins, bc in L.values():
            tot[bc] += 1
            if ins != bc:
                bad[bc] += 1
        return {w: (bad[w] / tot[w], tot[w]) for w in tot if tot[w] >= 500}
    per_fc = {Path(p).stem: rates(p) for p in [a.truth, *a.extra_truth]}
    base = per_fc[Path(a.truth).stem]
    mixed = sorted((w for w, (f, _) in base.items() if f >= 0.02),
                   key=lambda w: -base[w][0])
    stability = []
    for w in mixed:
        fr = [per_fc[k][w][0] for k in per_fc if w in per_fc[k]]
        stability.append({"barcode": w,
                          "foreign_insert_rate": round(base[w][0], 4),
                          "n_reads": base[w][1],
                          "rate_per_flowcell": [round(x, 4) for x in fr],
                          "spread": round(max(fr) - min(fr), 4) if len(fr) > 1 else None})

    # A: fix the insert, vary the barcode
    by_ins = defaultdict(lambda: defaultdict(list))
    for r, (ins, bc) in seen.items():
        by_ins[ins][bc].append(pred[r] == bc)
    A, pooled_A = [], []
    for ins, groups in by_ins.items():
        g = {b: v for b, v in groups.items() if len(v) >= a.min_group}
        if len(g) < 2:
            continue
        A.append({"insert": ins, "n_barcodes": len(g),
                  "n_reads": sum(len(v) for v in g.values()),
                  "by_barcode": {b: {"n": len(v), "called_its_own_barcode": round(sum(v)/len(v), 5)}
                                 for b, v in sorted(g.items(), key=lambda x: -len(x[1]))}})
        for v in g.values():
            pooled_A += v

    # B: fix the barcode, vary the insert
    by_bc = defaultdict(lambda: defaultdict(list))
    for r, (ins, bc) in seen.items():
        by_bc[bc][ins].append(pred[r] == bc)
    B, pooled_B = [], []
    for bc, groups in by_bc.items():
        g = {i: v for i, v in groups.items() if len(v) >= a.min_group}
        if len(g) < 2:
            continue
        B.append({"barcode": bc, "n_inserts": len(g),
                  "n_reads": sum(len(v) for v in g.values()),
                  "by_insert": {i: {"n": len(v), "called_this_barcode": round(sum(v)/len(v), 5)}
                                for i, v in sorted(g.items(), key=lambda x: -len(x[1]))}})
        for v in g.values():
            pooled_B += v

    rec = {
        "experiment": "dna_barcode_vs_content",
        "question": ("With the barcode fixed does the call survive a change of "
                     "insert, and with the insert fixed does the call still "
                     "follow the barcode?"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "config": vars(a),
        "predictions_from": d.get("checkpoint", a.predictions),
        "n_scored": len(seen),
        "barcode_insert_mismatch_rate": round(mism / len(lab), 5),
        "mixed_wells": stability,
        "test_a_same_insert_different_barcode": {
            "cases": sorted(A, key=lambda x: -x["n_reads"]),
            "pooled_accuracy": round(sum(pooled_A) / len(pooled_A), 5) if pooled_A else None,
            "pooled_n": len(pooled_A)},
        "test_b_same_barcode_different_insert": {
            "cases": sorted(B, key=lambda x: -x["n_reads"]),
            "pooled_accuracy": round(sum(pooled_B) / len(pooled_B), 5) if pooled_B else None,
            "pooled_n": len(pooled_B)},
        "reading": ("Both tests near the overall agreement means the encoder "
                    "reads the barcode and the insert is not carrying the "
                    "result. Test B is the direct form: the same barcode on "
                    "different content."),
        "caveat": ("Alignment to the plasmid references labels the construct, "
                   "not the barcode. The two differ wherever the plate was "
                   "mis-loaded, so accuracy against plasmid identity charges a "
                   "demultiplexer for mis-plating and must not be read as "
                   "demultiplexing accuracy."),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=2))
    print(f"\n  A, same insert different barcode: {rec['test_a_same_insert_different_barcode']['pooled_accuracy']} "
          f"on {rec['test_a_same_insert_different_barcode']['pooled_n']:,} reads")
    print(f"  B, same barcode different insert: {rec['test_b_same_barcode_different_insert']['pooled_accuracy']} "
          f"on {rec['test_b_same_barcode_different_insert']['pooled_n']:,} reads")
    print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
