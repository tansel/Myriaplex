#!/usr/bin/env bash
# The experiment that separates the two things the replicate 1 split moved at
# once: same barcodes, different flow cell.
#
# Replicate 1 run GNXM190404 and replicate 2 run GNXM374544 both carry barcodes
# 1 to 24. Holding one out therefore changes the run while the vocabulary stays
# fixed, so the result speaks to run transfer alone, with no unseen barcodes to
# confound it. Against the replicate 1 numbers, which had both moving:
#
#   seen barcodes, seen runs      EER 0.232
#   unseen barcodes, held-out run EER 0.435 and 0.446
#
# If this run lands near 0.232, run change is not the problem and the failure
# is about barcodes never trained on. If it lands near 0.44, the encoder does
# not survive a change of flow cell and that is the thing to fix first.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
LOG=logs/rep2_comparison.log
exec >> "$LOG" 2>&1
echo "=================================================================="
echo "=== replicate 2 comparison started $(date -Is) ==="

EPOCHS="${EPOCHS:-20}"
SEED="${SEED:-0}"
STAGE=data/dpx_rep1

# ---- manifests -----------------------------------------------------------
if [ -f results/manifest_r1_1to24.npz ]; then
    echo "--- replicate 1 manifest present ---"
else
    echo "--- scanning replicate 1, GNXM190404 $(date -Is) ---"
    .venv/bin/python benchmarks/p2_encoder/build_manifest_rep1.py \
        --runs GNXM190404 --data-base "$STAGE" --label-base "$STAGE/labels" \
        --out results/manifest_r1_1to24.npz
fi

if [ -f results/manifest_r2_1to24.npz ]; then
    echo "--- replicate 2 manifest present ---"
else
    echo "--- scanning replicate 2, GNXM374544 $(date -Is) ---"
    .venv/bin/python benchmarks/p2_encoder/build_manifest_rep2.py \
        --ranges 1to24 --out results/manifest_r2_1to24.npz
fi

for f in results/manifest_r1_1to24.npz results/manifest_r2_1to24.npz; do
    [ -f "$f" ] || { echo "!!! $f missing, stopping"; exit 1; }
done

# ---- merge ---------------------------------------------------------------
echo "--- merging $(date -Is) ---"
.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, ".")
from myriaplex.io import Manifest, merge_manifests
a = Manifest.load("results/manifest_r1_1to24.npz")
b = Manifest.load("results/manifest_r2_1to24.npz")
m = merge_manifests([a, b])
shared = set(a.barcodes) & set(b.barcodes)
print(f"replicate 1: {len(a)} reads, {a.n_labelled} labelled, {len(a.barcodes)} barcodes")
print(f"replicate 2: {len(b)} reads, {b.n_labelled} labelled, {len(b.barcodes)} barcodes")
print(f"shared barcode names: {len(shared)}")
if len(shared) < 10:
    print("!!! the two replicates barely share a vocabulary, which is the whole "
          "point of this comparison. Stopping.")
    sys.exit(1)
m.save("results/manifest_r1r2_1to24.npz")
print(f"merged: {len(m)} reads, {m.n_labelled} labelled, "
      f"{len(m.barcodes)} barcodes, {len(m.runs)} runs")
PY
[ -f results/manifest_r1r2_1to24.npz ] || { echo "!!! merge failed"; exit 1; }

# ---- train ---------------------------------------------------------------
echo "--- training $(date -Is) ---"
.venv/bin/python benchmarks/p2_encoder/train_encoder.py \
    --manifest results/manifest_r1r2_1to24.npz \
    --protocol cross_run \
    --n-barcodes 0 \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --tag "r1r2_1to24_seed${SEED}"

echo "=== replicate 2 comparison done $(date -Is) ==="
