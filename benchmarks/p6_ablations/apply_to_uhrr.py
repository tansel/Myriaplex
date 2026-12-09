"""Apply an HG002-trained encoder to UHRR without retraining.

Both DRB004 runs of HG002 share a sample, so a cross-run split there cannot
rule out the encoder keying on something sample specific. UHRR carries the same
four barcodes on a different biological sample and was never seen in training,
so it separates "learned the barcode" from "learned the library".

References are rebuilt from UHRR reads, because the point is whether the
embedding space transfers, not whether the stored reference vectors do. The
encoder is frozen throughout.
"""
from __future__ import annotations
import argparse, collections, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from myriaplex.io import Manifest, WindowDataset, make_loader, build_manifest
from myriaplex.model import build_encoder
from myriaplex.train import git_commit, hardware

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--pod5", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--window", type=int, default=8192)
ap.add_argument("--skip", type=int, default=1000)
ap.add_argument("--ref-per-class", type=int, default=2000)
ap.add_argument("--max-query", type=int, default=60000)
ap.add_argument("--batch-size", type=int, default=96)
# One worker, not the usual three. Three dataloader workers reading this
# single-file manifest all open the same pod5 at once and the third fails with
# "Invalid: Failed to make temporary directory", at any read count. One and two
# workers are fine, and the DRB004 manifest never hit it because its four pod5
# files send each worker to a different one. Not root-caused beyond that.
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--device", default="cuda:0")
# Rebuilding the references from UHRR shows the embedding space transfers, but
# it absorbs any sample-level offset and so flatters a deployment that enrols
# barcodes once and then meets a new sample. Point this at the HG002 manifest to
# build the index on HG002 instead and never touch a UHRR read for reference.
ap.add_argument("--ref-manifest", default=None,
                help="build the index from this manifest instead of from UHRR")
ap.add_argument("--ref-run", default=None,
                help="restrict --ref-manifest to one run, normally the run held "
                     "out of training")
ap.add_argument("--out", required=True)
args = ap.parse_args()

device = torch.device(args.device)
ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
cfg = ck.get("model_cfg") or ck.get("config", {}).get("model") or {"embed_dim": 192}
enc = build_encoder(cfg).to(device).eval()
enc.load_state_dict(ck.get("encoder") or ck.get("model") or ck.get("state_dict"))
print(f"  encoder: {Path(args.checkpoint).name} (trained on HG002 only)")

lab, score = {}, {}
with open(args.labels, encoding="utf-8") as fh:
    for line in fh:
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3:
            lab[p[0]] = int(p[1]); score[p[0]] = float(p[2])
print(f"  {len(lab):,} UHRR labels available")

man, _ = build_manifest([{"path": args.pod5, "lab": "ont", "chemistry": "RNA004",
                          "run_id": "UHRR_PolyA_1"}], verbose=False)
print(f"  {len(man):,} reads in the pod5")
rid = [r.decode() if isinstance(r, bytes) else str(r) for r in man.read_id]
have = np.array([r in lab for r in rid])
y = np.array([lab.get(r, -1) for r in rid])
sc = np.array([score.get(r, np.nan) for r in rid])
print(f"  {int(have.sum()):,} of them carry a Dorado label")

# A first run matched zero reads, because the labels came from the head of each
# barcode BAM and the POD5 holds a different slice of the run. That surfaced as
# a ValueError inside np.concatenate several lines later, which named nothing.
if have.sum() < 100:
    sys.exit(f"only {int(have.sum())} of {len(man):,} pod5 reads carry a label. "
             "The label file and the pod5 cover different reads: build the "
             "labels from the pod5's own read ids rather than from a BAM prefix.")

rng = np.random.default_rng(0)
classes = sorted(set(y[have].tolist()))

if args.ref_manifest:
    # The index is built on HG002 and never sees a UHRR read, so a sample-level
    # offset in the embedding space is not absorbed by the references.
    ref_man = Manifest.load(args.ref_manifest)
    bc_num = {}
    for code, name in enumerate(ref_man.barcodes):
        digits = "".join(ch for ch in str(name) if ch.isdigit())
        if digits:
            bc_num[code] = int(digits)
    ref_y = np.array([bc_num.get(int(c), -1) for c in ref_man.barcode_code])
    keep = ref_y >= 0
    if args.ref_run:
        runs = list(ref_man.runs)
        if args.ref_run not in runs:
            sys.exit(f"--ref-run {args.ref_run} not in {runs}")
        keep &= (ref_man.run_code == runs.index(args.ref_run))
    need = args.skip + args.window
    keep &= (ref_man.n_samples >= need)
    ref_rows = []
    for c in classes:
        idx = np.flatnonzero(keep & (ref_y == c))
        if idx.size == 0:
            sys.exit(f"reference manifest has no reads for barcode {c}")
        ref_rows.append(rng.permutation(idx)[:min(args.ref_per_class, idx.size)])
    ref_rows = np.sort(np.concatenate(ref_rows))
    ref_labels = ref_y[ref_rows]
    q_rows = np.sort(rng.choice(np.flatnonzero(have),
                                min(args.max_query, int(have.sum())), replace=False))
    print(f"  {ref_rows.size:,} reference reads from {args.ref_manifest}"
          f"{' run ' + args.ref_run if args.ref_run else ''} (no UHRR reads), "
          f"{q_rows.size:,} UHRR query reads")
else:
    ref_man = man
    ref_rows = []
    for c in classes:
        idx = np.flatnonzero(have & (y == c) & (sc >= 1.0))
        if idx.size == 0: idx = np.flatnonzero(have & (y == c))
        k = min(args.ref_per_class, idx.size // 2)
        ref_rows.append(rng.permutation(idx)[:k])
    ref_rows = np.sort(np.concatenate(ref_rows))
    ref_labels = y[ref_rows]
    rest = np.setdiff1d(np.flatnonzero(have), ref_rows)
    q_rows = np.sort(rng.choice(rest, min(args.max_query, rest.size), replace=False))
    print(f"  {ref_rows.size:,} reference reads (score 1.0), {q_rows.size:,} query reads")

def embed(rows, src=None):
    ds = WindowDataset(src if src is not None else man, rows=rows,
                       window=args.window, skip=args.skip)
    dl = make_loader(ds, batch_size=args.batch_size,
                     num_workers=args.workers, shuffle=False)
    E, L, R = [], [], []
    with torch.no_grad():
        for b in dl:
            with torch.amp.autocast("cuda", enabled=True):
                e = enc(b["signal"].to(device), b["mask"].to(device))
            E.append(e.float().cpu()); R.append(b["row"])
    # make_loader sets persistent_workers, so this loader's workers outlive the
    # call unless they are shut down here. Each holds an open pod5 Reader.
    if hasattr(dl, "_iterator") and dl._iterator is not None:
        dl._iterator._shutdown_workers()
    del dl
    return torch.cat(E), torch.cat(R)

re_, rrow = embed(ref_rows, ref_man)
qe, qrow = embed(q_rows)
re_ = torch.nn.functional.normalize(re_, dim=1)
qe = torch.nn.functional.normalize(qe, dim=1)
# rrow holds manifest row ids, and ref_labels is ordered by ref_rows, so the
# labels have to be looked up rather than indexed with rrow directly. Indexing
# y with rrow would silently read UHRR labels at HG002 row numbers.
ry = ref_labels[np.searchsorted(ref_rows, rrow.numpy())]
qy = y[qrow.numpy()]; qs = sc[qrow.numpy()]
refs = torch.stack([re_[torch.tensor(ry == c)].mean(0) for c in classes])
refs = torch.nn.functional.normalize(refs, dim=1)
pred = np.array([classes[i] for i in (qe @ refs.T).argmax(1).tolist()])
ok = pred == qy
print(f"\n  agreement with Dorado on UHRR: {ok.mean():.4f}  (chance {1/len(classes):.4f})")

rows = []
for lo, hi in [(1.0,1.01),(0.96,1.0),(0.92,0.96),(0.88,0.92),(0.0,0.88)]:
    m = np.isfinite(qs) & (qs >= lo) & (qs < hi)
    if m.sum() < 50: continue
    tag = "= 1.00" if lo == 1.0 else f"{lo:.2f} to {hi:.2f}"
    print(f"    Dorado {tag:>13s}  {int(m.sum()):>7,} reads   agreement {ok[m].mean():.4f}")
    rows.append({"lo": lo, "hi": hi, "n": int(m.sum()), "agreement": round(float(ok[m].mean()), 5)})

rec = {"experiment": "apply_to_uhrr", "commit": git_commit(), "hardware": hardware(device),
       "config": vars(args), "n_classes": len(classes),
       "n_reference": int(ref_rows.size), "n_query": int(q_rows.size),
       "agreement": round(float(ok.mean()), 5), "chance": round(1/len(classes), 5),
       "by_confidence": rows,
       "note": ("Encoder trained on HG002 only and frozen. UHRR is a different "
                "biological sample carrying the same four ONT barcodes, so this "
                "separates learning the barcode from learning the library. "
                "Labels remain Dorado's calls, so this is agreement.")}
Path(args.out).write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
print(f"  wrote {args.out}")
