#!/usr/bin/env bash
# Does an episodic objective fix enrolment of unseen barcodes?
#
# Matched against the ArcFace run in every respect that is not the objective:
# same manifest, same cross-run split, same seed, so the same six barcodes are
# held out, same encoder. The ArcFace result to beat, on held-out barcodes
# against a floor of 0.042:
#
#   k=1   0.053      k=all  0.327      (trained-in 0.636 and 0.800)
#
# If episodic training moves the k=1 number off the floor, the objective was
# the problem and C3 is recoverable. If it does not, the representation cannot
# carry unseen barcodes and the claim needs rewriting rather than retraining.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
exec >> logs/c3_episodic.log 2>&1
echo "=================================================================="
echo "=== episodic C3 started $(date -Is) ==="

EPOCHS="${EPOCHS:-20}"
SEED="${SEED:-0}"
NHOLD="${NHOLD:-6}"
MANIFEST=results/manifest_r1r2_1to24.npz
TAG="c3epi_hold${NHOLD}_seed${SEED}"

[ -f "$MANIFEST" ] || { echo "!!! $MANIFEST missing"; exit 1; }

if ls results/p2_train_*"${TAG}".json > /dev/null 2>&1; then
    echo "--- training already done for $TAG ---"
else
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MANIFEST" --protocol cross_run --n-barcodes 0 \
        --episodic --holdout-barcodes "$NHOLD" \
        --seed "$SEED" --epochs "$EPOCHS" --tag "$TAG"
fi

REC=$(ls -t results/p2_train_*"${TAG}".json 2>/dev/null | head -1)
EMB=$(ls -t results/p2_train_*"${TAG}"_embeddings.npz 2>/dev/null | head -1)
[ -n "$REC" ] && [ -n "$EMB" ] || { echo "!!! no record produced"; exit 1; }

.venv/bin/python benchmarks/p3_index/run_index.py \
    --embeddings "$EMB" --manifest "$MANIFEST" --holdout-from "$REC" \
    --seed "$SEED" --tag "$TAG"

echo "=== episodic C3 done $(date -Is) ==="
