#!/usr/bin/env bash
# Retrain with dwell augmentation, then rerun the domain gap sweep.
#
# The old encoder saw only zero-jitter signal and its zero-shot tolerance ran
# out between dwell deviation 4 and 16. If augmentation is the fix, the sweep
# curve should move right. If it does not, the embedding cannot absorb timing
# variation and the zero-shot arm needs an explicit alignment step instead.
#
# Everything else is held to the previous run: same manifest, same 2,000
# held-out barcodes, same seed, same window, same epochs.
set -uo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
exec >> logs/dwell_aug.log 2>&1
echo "=================================================================="
echo "=== dwell augmentation run started $(date -Is) ==="

EPOCHS="${EPOCHS:-15}"
SEED="${SEED:-0}"
NHOLD="${NHOLD:-2000}"
SIGMA="${SIGMA:-0.8}"
MANIFEST=results/manifest_sim.npz
TAG="dwellaug${SIGMA}_hold${NHOLD}_seed${SEED}"

[ -f "$MANIFEST" ] || { echo "!!! $MANIFEST missing"; exit 1; }

if ls results/p2_train_*"${TAG}".json > /dev/null 2>&1; then
    echo "--- training already done for $TAG ---"
else
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MANIFEST" --protocol random_read --n-barcodes 0 \
        --holdout-barcodes "$NHOLD" --window 5952 --skip 0 \
        --dwell-sigma "$SIGMA" \
        --seed "$SEED" --epochs "$EPOCHS" --tag "$TAG"
fi

CK=$(ls -t results/p2_train_*"${TAG}"_checkpoint.pt 2>/dev/null | head -1)
EMB=$(ls -t results/p2_train_*"${TAG}"_embeddings.npz 2>/dev/null | head -1)
REC=$(ls -t results/p2_train_*"${TAG}".json 2>/dev/null | head -1)
[ -n "$CK" ] || { echo "!!! no checkpoint produced"; exit 1; }

echo "--- retrieval on held-out barcodes $(date -Is) ---"
.venv/bin/python benchmarks/p3_index/run_index.py \
    --embeddings "$EMB" --manifest "$MANIFEST" --holdout-from "$REC" \
    --k-shots "1,2,4,8,0" --seed "$SEED" --tag "$TAG"

echo "--- domain gap sweep with the augmented encoder $(date -Is) ---"
cd benchmarks/p6_ablations
PYTHONPATH=. ../../.venv/bin/python domain_gap_sweep.py \
    --checkpoint "../../$CK" --fasta ../../data/10KBarcodes.txt \
    --n-barcodes 200 --window 5952 --skip 0 \
    --out "../../results/domain_gap_sweep_${TAG}.json"

echo "=== dwell augmentation run done $(date -Is) ==="
