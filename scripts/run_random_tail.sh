#!/usr/bin/env bash
# How much does a confounded library flatter a demultiplexer? Built, not argued.
#
# Three arms of simulated ONT barcodes differing only in the tail after the
# barcode: a fresh random tail per read (content carries nothing), one tail per
# barcode (content identifies the barcode perfectly, the structure SCBC-96 has),
# and one tail shared by all (content uninformative but constant).
#
# Each arm is simulated twice with independent squigulator seeds, and those two
# batches are treated as two runs so the split is cross-run rather than
# read-level. That is the closest analogue simulation allows: the two batches
# share barcode identity and differ in every draw the simulator makes.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }

BC=${BC:-data/barcode_refs/b96_RNA002.barcodes.fa}
NBC=${NBC:-24}
PER=${PER:-400}
TAIL=${TAIL:-600}
PROFILE=${PROFILE:-rna-r9-min}
GPU=${GPU:-0}
SEEDS=${SEEDS:-0 1 2}
WORK=${WORK:-/tmp/random_tail}
ARMS=${ARMS:-random per_barcode shared}

mkdir -p "$WORK"

for seed in $SEEDS; do
  for arm in $ARMS; do
    tag="rtail_${arm}_seed${seed}"
    if compgen -G "results/p2_train_*_${tag}.json" > /dev/null; then
      log "  $tag already done"; continue
    fi

    # Two independent simulations act as two runs.
    log "--- $tag: simulating ---"
    for batch in A B; do
      bseed=$((seed * 100 + $( [ "$batch" = "A" ] && echo 0 || echo 50 )))
      .venv/bin/python benchmarks/p6_ablations/random_tail_binning.py \
        --barcodes "$BC" --arms "$arm" --n-barcodes "$NBC" \
        --reads-per-barcode "$PER" --tail-len "$TAIL" --profile "$PROFILE" \
        --work "$WORK/${batch}_s${seed}" --seed "$bseed" \
        --out "results/rtail_gen_${arm}_seed${seed}_${batch}.json" \
        2>&1 | sed "s/^/    /"
    done

    log "  building a manifest with the two batches as two runs"
    .venv/bin/python - "$WORK" "$seed" "$arm" <<'PY' 2>&1 | sed "s/^/    /"
import sys, glob
from myriaplex.io import build_manifest
work, seed, arm = sys.argv[1], sys.argv[2], sys.argv[3]
srcs = []
for batch in ("A", "B"):
    hits = glob.glob(f"{work}/{batch}_s{seed}/{arm}_seed*.slow5")
    for h in hits:
        srcs.append({"path": h, "lab": "sim", "chemistry": "RNA002",
                     "run_id": f"sim{batch}"})
if len(srcs) < 2:
    raise SystemExit(f"expected two batches, found {len(srcs)}")
man, _ = build_manifest(srcs, verbose=False)

# Squigulator writes the read id as `S1_N!<contig>!start!end!strand`, so the
# scanner's barcode is the contig name, which carries a `_r<i>` suffix to keep
# contigs unique. Strip it so reads of one barcode share one label.
import re, numpy as np
old = list(man.barcodes)
lab = [re.sub(r"_r\d+$", "", b) for b in old]
uniq = sorted(set(lab))
remap = {i: uniq.index(lab[i]) for i in range(len(old))}
man.barcode_code = np.array([remap[int(c)] if c >= 0 else -1
                             for c in man.barcode_code], dtype=np.int32)
man.barcodes = uniq
man.save(f"results/manifest_rtail_{arm}_seed{seed}.npz")
import collections
per = collections.Counter(man.barcode_code.tolist())
print(f"manifest: {len(man):,} reads, runs {list(man.runs)}, "
      f"barcodes {len(man.barcodes)}, reads per barcode "
      f"{min(per.values())} to {max(per.values())}")
PY

    log "--- $tag: training ---"
    CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
      benchmarks/p2_encoder/train_encoder.py \
      --manifest "results/manifest_rtail_${arm}_seed${seed}.npz" \
      --protocol cross_run --window 8192 --skip 0 \
      --epochs 8 --seed "$seed" --tag "$tag" 2>&1 | sed "s/^/    /"
    compgen -G "results/p2_train_*_${tag}.json" > /dev/null \
      || log "  !!! $tag produced no record"
  done
done

log "=== comparison ==="
.venv/bin/python - <<'PY'
import glob, json, statistics as st
print(f"  {'tail':30s} {'test EER':>18s}  {'content carries':>18s}")
rows = [("random", "a fresh tail per read", "nothing"),
        ("per_barcode", "one tail per barcode", "the barcode, perfectly"),
        ("shared", "one tail for all barcodes", "nothing, but constant")]
got = {}
for arm, desc, carries in rows:
    e = []
    for f in sorted(glob.glob(f"results/p2_train_*_rtail_{arm}_seed*.json")):
        d = json.load(open(f))
        v = d["result"]["test"]["verification"]
        if "eer" in v:
            e.append(float(v["eer"]))
    got[arm] = e
    if not e:
        print(f"  {desc:30s} {'no records':>18s}  {carries:>18s}")
        continue
    sd = st.stdev(e) if len(e) > 1 else 0.0
    print(f"  {desc:30s} {st.mean(e):9.4f} +/- {sd:.4f}  {carries:>18s}")
if got.get("random") and got.get("per_barcode"):
    r, p = st.mean(got["random"]), st.mean(got["per_barcode"])
    print()
    print(f"  Binning on the barcode alone: EER {r:.4f}")
    print(f"  With the tail identifying the barcode: EER {p:.4f}")
    if p > 0:
        print(f"  A confounded library divides the error by {r/p:.1f}.")
PY
log "=== done ==="
