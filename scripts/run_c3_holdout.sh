#!/usr/bin/env bash
# C3: can a barcode the encoder never trained on be enrolled at inference?
#
# Six of the 24 barcodes are removed from training entirely. Their reads stay
# in val and test, so at the end they are enrolled from held-out reads of one
# flow cell and queried with reads from the other, exactly like any other
# barcode. Three numbers come out of it:
#
#   trained-in    the upper bound, barcodes the encoder did learn
#   held-out      the claim, barcodes it never saw
#   random floor  1/24, what guessing would give
#
# If held-out lands near trained-in, enrolment works. If it lands near the
# floor, the current objective does not produce a representation that extends
# to new barcodes, and that reshapes the paper.
#
# Detached and resumable: each step skips itself if its output exists.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
exec >> logs/c3_holdout.log 2>&1
echo "=================================================================="
echo "=== C3 held-out barcode test started $(date -Is) ==="

EPOCHS="${EPOCHS:-20}"
SEED="${SEED:-0}"
NHOLD="${NHOLD:-6}"
MANIFEST=results/manifest_r1r2_1to24.npz

[ -f "$MANIFEST" ] || { echo "!!! $MANIFEST missing"; exit 1; }

TAG="c3_hold${NHOLD}_seed${SEED}"

if ls results/p2_train_*"${TAG}".json > /dev/null 2>&1; then
    echo "--- training already done for $TAG ---"
else
    echo "--- training with $NHOLD barcodes held out $(date -Is) ---"
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MANIFEST" \
        --protocol cross_run \
        --n-barcodes 0 \
        --holdout-barcodes "$NHOLD" \
        --seed "$SEED" \
        --epochs "$EPOCHS" \
        --tag "$TAG"
fi

REC=$(ls -t results/p2_train_*"${TAG}".json 2>/dev/null | head -1)
EMB=$(ls -t results/p2_train_*"${TAG}"_embeddings.npz 2>/dev/null | head -1)
if [ -z "$REC" ] || [ -z "$EMB" ]; then
    echo "!!! training produced no record, stopping"
    exit 1
fi

echo "--- retrieval, splitting trained-in from held-out $(date -Is) ---"
.venv/bin/python benchmarks/p3_index/run_index.py \
    --embeddings "$EMB" \
    --manifest "$MANIFEST" \
    --holdout-from "$REC" \
    --seed "$SEED" \
    --tag "$TAG"

echo "=== C3 held-out barcode test done $(date -Is) ==="
