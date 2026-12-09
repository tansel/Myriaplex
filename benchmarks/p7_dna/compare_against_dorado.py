"""Dorado against Myriaplex trained on plasmid identity, on identical reads.

Both are scored against the same independent label: which plasmid a read came
from, taken from alignment against the 96 published references and kept only
where the best hit beats the best hit on any other plasmid by a margin.

Everything is computed on reads both tools answered for, so the comparison is
not between different populations. barcode69 and barcode75 are excluded: 93% of
barcode69's reads carry plasmid 75 on every flow cell and the two references
share no k-mers, so the published pairing is wrong for that entry and neither
tool can be judged on it.
"""
from __future__ import annotations

import argparse, gzip, json, os, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from myriaplex.provenance import git_commit                     # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DROP = {"barcode69", "barcode75"}


def load_truth(path, min_margin):
    truth, margin = {}, {}
    with gzip.open(path, "rt") as fh:
        h = next(fh).rstrip("\n").split("\t")
        i_id, i_bc, i_mg = h.index("read_id"), h.index("aligned_barcode"), h.index("margin")
        for l in fh:
            p = l.rstrip("\n").split("\t")
            if float(p[i_mg]) < min_margin:
                continue
            truth[p[i_id]] = p[i_bc]
    return truth


def load_preds(paths):
    """read_id -> {model tag: call}, plus Dorado's own call where recorded."""
    preds, dorado = defaultdict(dict), {}
    for tag, path in paths:
        d = json.load(open(path))
        if "per_read" not in d:
            print(f"  {path} has no per-read block, skipped")
            continue
        for r in d["per_read"]:
            preds[r["read_id"]][tag] = r["pred"]
            # only the Dorado-labelled run carries Dorado's call in this field
            if tag == "dorado_trained":
                dorado[r["read_id"]] = r["dorado"]
    return preds, dorado


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--dorado-trained", required=True,
                    help="score record from the model trained on Dorado's calls")
    ap.add_argument("--aligned-trained", nargs="+", required=True,
                    help="one score record per seed, trained on alignment labels")
    ap.add_argument("--min-margin", type=float, default=0.10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    truth = load_truth(a.truth, a.min_margin)
    paths = [("dorado_trained", a.dorado_trained)]
    paths += [(f"aligned_seed{i}", p) for i, p in enumerate(a.aligned_trained)]
    preds, dorado = load_preds(paths)
    tags = [t for t, _ in paths]

    common = [r for r, d in preds.items()
              if r in truth and len(d) == len(tags)
              and truth[r] not in DROP and dorado.get(r) not in DROP
              and r in dorado]
    print(f"  reads answered by every model, labelled and confident: {len(common):,}")

    def acc(call):
        return sum(1 for r in common if call(r) == truth[r]) / len(common)

    rows = [("Dorado", acc(lambda r: dorado[r]))]
    rows.append(("Myriaplex, trained on Dorado's calls",
                 acc(lambda r: preds[r]["dorado_trained"])))
    al = [t for t in tags if t.startswith("aligned_")]
    for t in al:
        rows.append((f"Myriaplex, trained on plasmid identity ({t.split('_')[-1]})",
                     acc(lambda r, t=t: preds[r][t])))
    if len(al) > 1:
        import statistics as st
        vals = [acc(lambda r, t=t: preds[r][t]) for t in al]
        rows.append((f"Myriaplex, trained on plasmid identity (mean of {len(al)})",
                     st.mean(vals)))

    print(f"\n  against plasmid identity{'':<28}{'accuracy':>10}{'error':>10}")
    for name, v in rows:
        print(f"  {name:<52}{v:>10.5f}{1-v:>10.5f}")

    # The same models scored against the barcode that was ligated, which is what
    # a demultiplexer is asked for. Dorado's call supplies it, so Dorado scores
    # 1.0 here by construction and is omitted. The two targets disagree wherever
    # the plate was mis-loaded, which is why both columns are needed to say what
    # a training label bought.
    def acc_bc(call):
        return sum(1 for r in common if call(r) == dorado[r]) / len(common)

    bc_rows = [("Myriaplex, trained on Dorado's calls",
                acc_bc(lambda r: preds[r]["dorado_trained"]))]
    for t in al:
        bc_rows.append((f"Myriaplex, trained on plasmid identity ({t.split('_')[-1]})",
                        acc_bc(lambda r, t=t: preds[r][t])))
    if len(al) > 1:
        import statistics as st
        bvals = [acc_bc(lambda r, t=t: preds[r][t]) for t in al]
        bc_rows.append((f"Myriaplex, trained on plasmid identity (mean of {len(al)})",
                        st.mean(bvals)))
        bc_sd = st.stdev(bvals)
    else:
        bc_sd = None

    print(f"\n  against the ligated barcode{'':<25}{'accuracy':>10}{'error':>10}")
    for name, v in bc_rows:
        print(f"  {name:<52}{v:>10.5f}{1-v:>10.5f}")

    concordant = [r for r in common if dorado[r] == truth[r]]
    print(f"\n  the two targets agree on {len(concordant)/len(common):.5f} of these reads, "
          f"so {len(common)-len(concordant)} carry a barcode and an insert that disagree")

    # confusion: where each tool goes wrong, and whether they go wrong together
    best = al[0] if al else "dorado_trained"
    conf = {}
    for name, call in (("dorado", lambda r: dorado[r]),
                       ("dorado_trained", lambda r: preds[r]["dorado_trained"]),
                       ("aligned", lambda r: preds[r][best])):
        c = Counter((truth[r], call(r)) for r in common if call(r) != truth[r])
        conf[name] = c
        print(f"\n  {name}: {sum(c.values()):,} errors over {len(common):,} reads")
        for (t, p), n in c.most_common(5):
            print(f"    {t} called {p}: {n:,}")

    per_bc = {}
    for bc in sorted({truth[r] for r in common}):
        rs = [r for r in common if truth[r] == bc]
        per_bc[bc] = {"n": len(rs),
                      "dorado": round(sum(1 for r in rs if dorado[r] == bc)/len(rs), 5),
                      "aligned": round(sum(1 for r in rs if preds[r][best] == bc)/len(rs), 5)}
    worst = sorted(per_bc.items(), key=lambda kv: kv[1]["aligned"])[:5]
    print("\n  weakest barcodes for the plasmid-trained model:")
    for bc, d in worst:
        print(f"    {bc}: ours {d['aligned']:.4f}  dorado {d['dorado']:.4f}  n={d['n']:,}")

    rec = {"experiment": "dna_dorado_vs_myriaplex",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "git_commit": git_commit(), "config": vars(a),
           "n_reads": len(common), "min_margin": a.min_margin,
           "accuracy_against_ligated_barcode": {k: round(v, 5) for k, v in bc_rows},
           "accuracy_against_ligated_barcode_sd": (round(bc_sd, 5) if bc_sd else None),
           "barcode_and_insert_agree": round(len(concordant) / len(common), 5),
           "excluded_barcodes": sorted(DROP),
           "label_source": "alignment to the 96 published plasmid references",
           "accuracy": {name: round(v, 5) for name, v in rows},
           "errors": {k: {f"{t}->{p}": n for (t, p), n in v.most_common(20)}
                      for k, v in conf.items()},
           "per_barcode": per_bc,
           "note": ("Accuracy against plasmid identity, so this is accuracy and "
                    "not agreement. Dorado is scored on the same reads. The "
                    "model trained on Dorado's calls reproduces Dorado "
                    "including its errors, which is what caps it.")}
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=2)
    print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
