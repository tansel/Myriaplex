"""An independent label for the DNA reads, from the plasmid rather than Dorado.

Every figure reported for the DNA kit so far is agreement with Dorado's own
barcode call, because that is the only label the release ships per read. This
dataset allows better. Its sample sheet maps each of the 96 barcodes to a
different plasmid, one to one, and publishes a reference sequence for each. A
read can therefore be labelled by what it is rather than by what Dorado called
it: align it against all 96 references and take the best hit.

The label is independent in the way that matters. It comes from the insert,
which is thousands of bases long, and never touches the barcode region any
demultiplexer reads. Note what it identifies: the plasmid a read came from, not
the oligo physically ligated to it. For a chimera or a misligation those differ,
and the alignment reports the molecule rather than the tag. For the question a
laboratory actually asks, which sample is this read from, the alignment is the
better answer, and it is the one that lets accuracy be reported instead of
agreement.

Reads are taken from the published basecalls and streamed, because only the
identifiers were kept the first time and the sequences are needed now.
"""
from __future__ import annotations

import argparse, csv, gzip, json, os, sys, urllib.request
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://ont-open-data.s3.eu-west-1.amazonaws.com"
PREFIX = "plasmid_2025.04"


def s3_keys(prefix: str):
    tok, out = "", []
    while True:
        url = f"{BASE}/?list-type=2&max-keys=1000&prefix={prefix}"
        if tok:
            t = tok.replace("+", "%2B").replace("/", "%2F").replace("=", "%3D")
            url += f"&continuation-token={t}"
        with urllib.request.urlopen(url, timeout=120) as r:
            body = r.read().decode()
        out += [k.split("</Key>")[0] for k in body.split("<Key>")[1:]]
        if "<NextContinuationToken>" not in body:
            break
        tok = body.split("<NextContinuationToken>")[1].split("</")[0]
    return out


_A = _MINQ = _MINL = None


def _init(ref_path, min_mapq, min_len):
    """Each worker builds its own aligner; a minimap2 index does not fork."""
    global _A, _MINQ, _MINL
    import mappy
    _A = mappy.Aligner(ref_path, preset="map-ont", best_n=5)
    _MINQ, _MINL = min_mapq, min_len


def _one_file(key):
    """Place every read in one fastq, returning rows and counters."""
    import os as _os, urllib.request as _u
    base = _os.path.basename(key)
    bc = ""
    for part in base.replace(".fastq", "").split("_"):
        if part.startswith("barcode") or part == "unclassified":
            bc = part
    rows, seen, mapped, lowq, short = [], 0, 0, 0, 0
    with _u.urlopen(f"{BASE}/{key}", timeout=3600) as r:
        for j, line in enumerate(r):
            if j % 4 == 0:
                rid = line.decode(errors="ignore")[1:].split()[0]
            elif j % 4 == 1:
                seq = line.decode(errors="ignore").strip()
                seen += 1
                if len(seq) < _MINL:
                    short += 1; continue
                # mappy exposes no DP score, so matches minus edit distance
                # stands in for it. Both are bounded by read length, so neither
                # favours a longer reference.
                _sc = lambda h: h.mlen - h.NM
                hits = sorted(_A.map(seq), key=lambda h: -_sc(h))
                if not hits:
                    continue
                best = hits[0]
                # the margin to the best hit on a *different* plasmid is what
                # says whether this read identifies its molecule at all
                second = next((h for h in hits[1:] if h.ctg != best.ctg), None)
                bs = _sc(best)
                margin = ((bs - _sc(second)) / bs) if second and bs > 0 else 1.0
                if best.mapq < _MINQ:
                    lowq += 1; continue
                mapped += 1
                rows.append((rid, best.ctg, bc, best.mapq, best.mlen,
                             bs,
                             second.ctg if second else "",
                             _sc(second) if second else 0,
                             round(margin, 4)))
    return rows, seen, mapped, lowq, short


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flowcell", required=True, help="basecall dir, e.g. FBC27848")
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", default="sup")
    ap.add_argument("--min-mapq", type=int, default=20,
                    help="below this the assignment is not trusted")
    ap.add_argument("--min-len", type=int, default=500,
                    help="very short reads carry too little insert to place")
    ap.add_argument("--min-margin", type=float, default=0.10,
                    help="how far the best alignment must beat the best hit on "
                         "a different plasmid, as a fraction of its own score")
    ap.add_argument("--jobs", type=int, default=0,
                    help="parallel workers; 0 means one per core less one. "
                         "Alignment is the cost, not the download, so this is "
                         "close to linear in cores.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import mappy
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)

    # the sample sheet is the barcode to plasmid mapping, published with the data
    ss = work / "sample_sheet.csv"
    if not ss.exists():
        urllib.request.urlretrieve(f"{BASE}/{PREFIX}/analysis/inputs/sample_sheet.csv", ss)
    sheet = {r["alias"]: r["barcode"] for r in csv.DictReader(open(ss))}
    print(f"  sample sheet: {len(sheet)} barcodes")

    # one fasta holding all 96 references, each named for its barcode
    comb = work / "all_references.fasta"
    if not comb.exists():
        keys = [k for k in s3_keys(f"{PREFIX}/analysis/inputs/references/full_reference/")
                if k.endswith(".fasta")]
        with open(comb, "w") as out:
            for k in sorted(keys):
                alias = os.path.basename(k).split(".")[0]
                bc = sheet.get(alias)
                if not bc:
                    continue
                with urllib.request.urlopen(f"{BASE}/{k}", timeout=120) as r:
                    seq = "".join(l.decode().strip() for l in r
                                  if not l.startswith(b">"))
                out.write(f">{bc}\n{seq}\n")
        print(f"  combined {len(keys)} references into {comb.name}")

    print("  indexing references")
    aln = mappy.Aligner(str(comb), preset="map-ont", best_n=2)
    if not aln:
        raise SystemExit("failed to index the references")

    keys = [k for k in s3_keys(f"{PREFIX}/basecalls/{a.model}/{a.flowcell}/")
            if k.endswith(".fastq")]
    print(f"  {len(keys)} fastq files for {a.flowcell}")

    jobs = a.jobs or max(1, os.cpu_count() - 1)
    print(f"  aligning across {jobs} workers")
    with ProcessPoolExecutor(
            max_workers=jobs, initializer=_init,
            initargs=(str(comb), a.min_mapq, a.min_len)) as ex:
        parts = list(ex.map(_one_file, sorted(keys), chunksize=1))

    rows, n_reads, n_mapped, n_lowq, n_short = [], 0, 0, 0, 0
    for r, seen, mapped, lowq, short in parts:
        rows += r; n_reads += seen; n_mapped += mapped
        n_lowq += lowq; n_short += short
    print(f"  {len(keys)} files, {n_reads:,} reads, {n_mapped:,} placed")

    tsv = Path(a.out).with_suffix(".tsv.gz")
    with gzip.open(tsv, "wt") as fh:
        fh.write("read_id\taligned_barcode\tdorado_barcode\tmapq\tmatch_len"
                 "\tscore\trunner_up\trunner_up_score\tmargin\n")
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")

    MARGIN = a.min_margin
    both = [(x[1], x[2]) for x in rows if x[2].startswith("barcode")]
    agree = sum(1 for al, do in both if al == do)
    conf = [(x[1], x[2]) for x in rows
            if x[2].startswith("barcode") and x[8] >= MARGIN]
    conf_agree = sum(1 for al, do in conf if al == do)
    rec = {
        "experiment": "dna_true_labels_by_alignment",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "flowcell": a.flowcell, "basecall_model": a.model,
        "min_mapq": a.min_mapq, "min_len": a.min_len,
        "n_reads_seen": n_reads, "n_placed": n_mapped,
        "n_too_short": n_short, "n_below_mapq": n_lowq,
        "min_margin_for_confident": MARGIN,
        "dorado_vs_alignment": {
            "n_compared": len(both),
            "agreement": round(agree / len(both), 5) if both else None},
        "dorado_vs_alignment_confident_only": {
            "n_compared": len(conf),
            "agreement": round(conf_agree / len(conf), 5) if conf else None,
            "what_this_is": ("reads whose best alignment beats the best hit on "
                             "any other plasmid by the stated margin, so the "
                             "read identifies its molecule rather than a region "
                             "several plasmids share")},
        "labels_file": str(tsv),
        "note": ("The alignment label identifies the plasmid a read came from, "
                 "not the oligo ligated to it, and never sees the barcode "
                 "region. Where it disagrees with Dorado one of them is wrong, "
                 "and the alignment uses thousands of bases where the barcode "
                 "caller uses about twenty-four."),
    }
    Path(a.out).write_text(json.dumps(rec, indent=2))
    print(f"\n  placed {n_mapped:,} of {n_reads:,} reads")
    print(f"  Dorado vs alignment: {rec['dorado_vs_alignment']['agreement']}")
    print(f"  wrote {a.out} and {tsv.name}")


if __name__ == "__main__":
    main()
