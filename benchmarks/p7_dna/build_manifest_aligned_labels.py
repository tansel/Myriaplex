"""Build a DNA manifest labelled by plasmid identity rather than by Dorado.

The model trained on Dorado's calls reaches 0.9909 against plasmid identity,
against Dorado's 0.9914, while agreeing with Dorado on 0.9995 of reads. On
0.86% of reads both are wrong together, and on none is the model right where
Dorado is not. The error is inherited from the label, so the obvious question
is what the same architecture does when the label is better. Figures are on the
14,177 confidently placed reads of Table 9, barcode69 and barcode75 excluded.

Two labels are available and they answer different questions. Dorado's call
says which oligo it read. The alignment says which plasmid the molecule is.
They agree on 99.14% of confidently placed reads; where they differ, one of them is wrong, or the
read is a chimera carrying one barcode and another plasmid's insert. Neither is
ground truth for the other, and a laboratory asking which sample a read came
from wants the second.

Only reads whose best alignment beats the best hit on any other plasmid by the
given margin are kept. A read sitting in sequence several plasmids share
identifies no sample and would be noise in training.
"""
from __future__ import annotations

import argparse, glob, gzip, json, os, sys
from collections import Counter
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from myriaplex.io import build_manifest                      # noqa: E402
from myriaplex.train import git_commit                       # noqa: E402


def load_aligned(path: str, min_margin: float) -> dict:
    m, dropped = {}, 0
    with gzip.open(path, "rt") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        i_id, i_bc = hdr.index("read_id"), hdr.index("aligned_barcode")
        i_mg = hdr.index("margin")
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if float(p[i_mg]) < min_margin:
                dropped += 1
                continue
            m[p[i_id]] = p[i_bc]
    return m, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--flowcells", nargs="+", required=True,
                    help="raw dir names, e.g. FBC27737_rep1")
    ap.add_argument("--labels-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--min-margin", type=float, default=0.10)
    ap.add_argument("--drop-barcodes", nargs="*", default=["barcode69", "barcode75"],
                    help="barcodes whose published reference does not match what "
                         "was sequenced under them. 93%% of barcode69's reads "
                         "carry plasmid 75 on every flow cell and the two "
                         "references share no k-mers, so two barcodes claim one "
                         "plasmid and neither can be labelled by alignment.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sources, summary = [], {}
    for fc in a.flowcells:
        base = fc.split("_rep")[0]
        lab = os.path.join(a.labels_dir, f"dna_true_labels_{base}.tsv.gz")
        if not os.path.exists(lab):
            raise SystemExit(f"no alignment labels for {fc}: {lab}")
        lm, dropped = load_aligned(lab, a.min_margin)
        if a.drop_barcodes:
            before = len(lm)
            lm = {k: v for k, v in lm.items() if v not in set(a.drop_barcodes)}
            print(f"    dropped {before - len(lm):,} reads on "
                  f"{', '.join(a.drop_barcodes)}")
        pods = sorted(glob.glob(os.path.join(a.data_root, "raw", fc, "*.pod5")))
        if not pods:
            raise SystemExit(f"no pod5 under {a.data_root}/raw/{fc}")
        counts = Counter(lm.values())
        summary[fc] = {"n_labelled": len(lm), "n_dropped_low_margin": dropped,
                       "n_barcodes": len(counts),
                       "smallest": min(counts.items(), key=lambda kv: kv[1]),
                       "largest": max(counts.items(), key=lambda kv: kv[1])}
        print(f"  {fc}: {len(lm):,} reads labelled by alignment over "
              f"{len(counts)} plasmids, {dropped:,} dropped below margin")
        sources.append({"path": os.path.join(a.data_root, "raw", fc, "*.pod5"),
                        "lab": "ont_open_data", "chemistry": "DNA_R10.4.1",
                        "run_id": fc, "label_map": lm})

    man, _ = build_manifest(sources)
    man.save(a.out)
    rec = {"experiment": "build_manifest_aligned_labels",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "git_commit": git_commit(),
           "label_source": ("minimap2 against the 96 published plasmid "
                            "references, best hit by matches minus edit "
                            "distance, keeping only reads that beat the best "
                            "hit on any other plasmid by the margin below"),
           "min_margin": a.min_margin, "flowcells": a.flowcells,
           "dropped_barcodes": a.drop_barcodes,
           "why_dropped": ("93% of barcode69's reads align to plasmid 75 on all "
                           "three flow cells and the two references share no "
                           "k-mers, so the published barcode-to-plasmid pairing "
                           "is wrong for that entry and two barcodes claim one "
                           "plasmid. Training on it would teach barcode69's "
                           "signal to predict barcode75."),
           "per_flowcell": summary, "manifest": a.out,
           "note": ("Labels say which plasmid the molecule is, not which oligo "
                    "was read. The two differ on about 2% of reads, and for a "
                    "chimera they differ by construction.")}
    out = a.out.replace(".npz", "_report.json")
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=2, default=str)
    print(f"  wrote {a.out} and {os.path.basename(out)}")


if __name__ == "__main__":
    main()
