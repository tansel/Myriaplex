#!/usr/bin/env bash
# Seeds 1 and 2 of the head-to-head model, so Figure 1 has a spread.
#
# The project requires three seeds for any headline number and the coverage
# curve is the headline. Seed 0 already exists: the dilation ablation's baseline
# arm used this exact config, manifest, split and epoch count, and its record is
# tagged hailoenv_baseline_seed0. Rerunning it would cost fifty minutes to
# reproduce a number we already have, so this fills in the other two and the
# collector reads all three.
#
# Only the retrieval side needs seeds. SeqTagger is a fixed trained model run
# through a pinned image, so its numbers are deterministic and repeating them
# would produce three identical rows.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
exec >> logs/h2h_seeds.log 2>&1
echo "=================================================================="
echo "=== head-to-head seeds started $(date -Is) ==="

SEEDS="${SEEDS:-1 2}"
EPOCHS="${EPOCHS:-20}"
MANIFEST="${MANIFEST:-results/manifest_r1r2_1to24.npz}"
GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

[ -f "$MANIFEST" ] || { echo "!!! $MANIFEST missing"; exit 1; }

# Do not contend with anything already on the card. Bracketed so the pattern
# cannot match this script's own command line.
echo "waiting for the GPU"
for _ in $(seq 1 2880); do
    pgrep -f "train_encode[r]|run_scalin[g]" > /dev/null 2>&1 || break
    sleep 30
done

for seed in $SEEDS; do
    tag="h2h_strided_seed${seed}"
    if ls results/p2_train_*"${tag}".json > /dev/null 2>&1; then
        echo "--- seed $seed already trained ---"
    else
        echo
        echo "--- training seed $seed $(date -Is) ---"
        .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
            --config configs/p2_encoder.yaml \
            --manifest "$MANIFEST" \
            --protocol cross_run \
            --n-barcodes 0 \
            --seed "$seed" \
            --epochs "$EPOCHS" \
            --tag "$tag" \
            || { echo "!!! seed $seed training failed"; continue; }
    fi

    emb=$(ls -t results/p2_train_*"${tag}"_embeddings.npz 2>/dev/null | head -1)
    if [ -z "$emb" ]; then echo "!!! no embeddings for seed $seed"; continue; fi

    if ls results/p3_index_*"${tag}".json > /dev/null 2>&1; then
        echo "--- seed $seed already indexed ---"
    else
        echo "--- retrieval for seed $seed $(date -Is) ---"
        .venv/bin/python benchmarks/p3_index/run_index.py \
            --embeddings "$emb" --manifest "$MANIFEST" \
            --seed "$seed" --tag "$tag" \
            || echo "!!! retrieval failed for seed $seed"
    fi
done

echo
echo "--- collecting $(date -Is) ---"
.venv/bin/python benchmarks/p4_headtohead/collect_h2h_seeds.py || echo "!!! collection failed"
echo "=== head-to-head seeds done $(date -Is) ==="
