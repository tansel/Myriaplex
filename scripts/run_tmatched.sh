#!/usr/bin/env bash
# Train with the transcript held constant across barcodes.
#
# Every genomic region contributes the same number of reads to each barcode, so
# transcript composition is identical across classes by construction. If
# accuracy holds up against the unmatched baseline, the encoder is reading the
# barcode and not the transcript.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }
GPU=${GPU:-1}
SEEDS=${SEEDS:-0 1 2}

for seed in $SEEDS; do
  tag="tmatched_seed${seed}"
  if compgen -G "results/p2_train_*_${tag}.json" > /dev/null; then log "  $tag done"; continue; fi
  log "--- $tag ---"
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
    benchmarks/p2_encoder/train_encoder.py \
    --manifest results/manifest_drb004_tmatched.npz --protocol cross_run \
    --window 8192 --skip 1000 --epochs 8 --seed "$seed" --tag "$tag" 2>&1 | sed "s/^/    /"
  compgen -G "results/p2_train_*_${tag}.json" > /dev/null || log "  !!! $tag no record"
done

log "=== comparison ==="
.venv/bin/python - <<'PY'
import glob, json, statistics as st
def grab(pat):
    e=[]
    for f in sorted(glob.glob(pat)):
        d=json.load(open(f)); v=d["result"]["test"]["verification"]
        if "eer" in v: e.append(float(v["eer"]))
    return e
rows=[("results/p2_train_*_tmatched_seed*.json","transcript held constant"),
      ("results/p2_train_*_hiconf_seed*.json","unmatched, high-confidence labels")]
print(f"  {'arm':34s} {'test EER':>18s}")
for pat,name in rows:
    e=grab(pat)
    if not e: print(f"  {name:34s} {'no records':>18s}"); continue
    print(f"  {name:34s} {st.mean(e):9.4f} +/- {(st.stdev(e) if len(e)>1 else 0):.4f}  ({len(e)} seeds)")
print()
print("  Similar EER means holding the transcript constant costs nothing, so the")
print("  encoder was reading the barcode. A large rise would mean it had been")
print("  leaning on transcript composition after all.")
PY
log "=== done ==="
