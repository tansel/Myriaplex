#!/usr/bin/env bash
# Does training on many barcodes produce an embedding that extends to new ones?
#
# The real data can only answer this with 18 training classes, which is far too
# few to learn what a barcode looks like in general rather than what those
# eighteen look like. The simulated set has 10,000, so this holds 2,000 out
# entirely, trains on the remaining 8,000, and enrols the held-out ones at
# inference exactly as the real C3 test does.
#
# It is a single synthetic run, so a read-level split is used deliberately.
# That is normally forbidden, and it is acceptable here for one reason: the
# generalisation being measured is across BARCODES, and the held-out barcodes
# are absent from training entirely. There is no run axis to leak across
# because there is only one run.
#
# This is simulated data and a mechanism test. It is not a paper number and
# must never be presented as one. Squigulator sets RNA004 dwell deviation to
# zero, so every read here is exactly 5952 samples with no timing jitter, which
# makes the task easier than reality in a way that matters.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
exec >> logs/c3_vocab_scaling.log 2>&1
echo "=================================================================="
echo "=== vocabulary scaling for C3 started $(date -Is) ==="

EPOCHS="${EPOCHS:-15}"
SEED="${SEED:-0}"
NHOLD="${NHOLD:-2000}"
MANIFEST=results/manifest_sim.npz
TAG="c3vocab_hold${NHOLD}_seed${SEED}"

[ -f "$MANIFEST" ] || { echo "!!! $MANIFEST missing"; exit 1; }

if ls results/p2_train_*"${TAG}".json > /dev/null 2>&1; then
    echo "--- training already done for $TAG ---"
else
    echo "--- training, $NHOLD of 10000 barcodes held out $(date -Is) ---"
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MANIFEST" \
        --protocol random_read \
        --n-barcodes 0 \
        --holdout-barcodes "$NHOLD" \
        --window 5952 --skip 0 \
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

echo "--- retrieval, trained-in against held-out $(date -Is) ---"
.venv/bin/python benchmarks/p3_index/run_index.py \
    --embeddings "$EMB" \
    --manifest "$MANIFEST" \
    --holdout-from "$REC" \
    --k-shots "1,2,4,8,0" \
    --seed "$SEED" \
    --tag "$TAG"

echo "=== vocabulary scaling for C3 done $(date -Is) ==="
