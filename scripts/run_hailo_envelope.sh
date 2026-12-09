#!/usr/bin/env bash
# What does staying inside Hailo's dilation envelope cost in accuracy?
#
# The deployed trunk uses dilation up to 32. Hailo publishes a compiled HEF for
# a network using at most 4, and none above it, so 32 is the open question. One
# configuration reaches the window inside that cap by striding at every stage
# instead: max dilation 4, strides (2,2,2), receptive field 10343 against the
# deployed 32327.
#
# The graph work is done and verified. What is unknown is accuracy, and only a
# training run answers that. Both arms run here rather than comparing against an
# older record, because the old runs differ in other ways and a difference of
# 0.02 means nothing if the two arms were not matched.
#
# Matched: same manifest, same cross-run split, same seed, same epochs, same
# window, same head. Different: max_dilation and stage_strides, nothing else.
#
# Detached and resumable. Each arm skips itself if its record exists.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
exec >> logs/hailo_envelope.log 2>&1
echo "=================================================================="
echo "=== dilation envelope ablation started $(date -Is) ==="

EPOCHS="${EPOCHS:-20}"
SEED="${SEED:-0}"
MANIFEST=results/manifest_r1r2_1to24.npz

[ -f "$MANIFEST" ] || { echo "!!! $MANIFEST missing"; exit 1; }

run_arm () {
    local name="$1" config="$2"
    local tag="hailoenv_${name}_seed${SEED}"

    if ls results/p2_train_*"${tag}".json > /dev/null 2>&1; then
        echo "--- $name already trained ---"
    else
        echo "--- training $name from $config $(date -Is) ---"
        .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
            --config "$config" \
            --manifest "$MANIFEST" \
            --protocol cross_run \
            --n-barcodes 0 \
            --seed "$SEED" \
            --epochs "$EPOCHS" \
            --tag "$tag"
    fi

    local rec emb
    rec=$(ls -t results/p2_train_*"${tag}".json 2>/dev/null | head -1)
    emb=$(ls -t results/p2_train_*"${tag}"_embeddings.npz 2>/dev/null | head -1)
    if [ -z "$rec" ] || [ -z "$emb" ]; then
        echo "!!! $name produced no record"
        return 1
    fi

    if ls results/p3_index_*"${tag}".json > /dev/null 2>&1; then
        echo "--- $name already indexed ---"
    else
        echo "--- retrieval for $name $(date -Is) ---"
        .venv/bin/python benchmarks/p3_index/run_index.py \
            --embeddings "$emb" --manifest "$MANIFEST" \
            --seed "$SEED" --tag "$tag"
    fi
}

# Baseline first, so if the box goes down the arm the paper already relies on
# is the one that exists.
run_arm baseline configs/p2_encoder.yaml
run_arm hailo4   configs/p6_hailo_envelope.yaml

echo "--- comparison $(date -Is) ---"
.venv/bin/python benchmarks/p6_ablations/compare_dilation_envelope.py \
    --seed "$SEED" || echo "!!! comparison failed"

echo "=== dilation envelope ablation done $(date -Is) ==="
