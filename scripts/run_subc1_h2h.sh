#!/usr/bin/env bash
# Does one sub-centre improve the number the paper actually reports?
#
# subc1 won the sweep by 0.021 EER on validation and 0.016 on test, confirmed on
# three seeds against a three-seed baseline. But the sweep runs the named_runs
# split: train on all four replicate 1 runs, validate on GNXM375544, test on
# GNXM374544. Figure 1 is a different configuration, cross_run on
# manifest_r1r2_1to24, and the coverage curve is what the paper leads with.
#
# An ablation that improves one configuration and is never checked on the other
# is a loose end a reviewer would pull. If subc1 carries over, the headline
# improves and the recommendation is unambiguous. If it does not, that is worth
# knowing before the paper recommends it.
#
# Three seeds, matched to the existing head-to-head runs in every other respect
# so the comparison is against numbers already in hand.
set -uo pipefail
cd ~/Dev/Myriaplex || exit 1
exec >> logs/subc1_h2h.log 2>&1
echo "=================================================================="
echo "=== subc1 in the head-to-head configuration $(date -Is) ==="

MANIFEST=results/manifest_r1r2_1to24.npz
[ -f "$MANIFEST" ] || { echo "!!! $MANIFEST missing"; exit 1; }
export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=index,name --format=csv,noheader | sed 's/^/  /'

for _ in $(seq 1 2880); do
    pgrep -f "train_encode[r]" > /dev/null 2>&1 || break
    sleep 30
done

for seed in 0 1 2; do
    tag="h2h_subc1_seed${seed}"
    if ls results/p3_index_*"${tag}".json > /dev/null 2>&1; then
        echo "--- seed $seed already done ---"; continue
    fi
    echo
    echo "--- seed $seed $(date -Is) ---"
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --config configs/p2_encoder.yaml --manifest "$MANIFEST" \
        --protocol cross_run --n-barcodes 0 --seed "$seed" --epochs 20 \
        --subcenters 1 --tag "$tag" || { echo "!!! seed $seed training failed"; continue; }

    emb=$(ls -t results/p2_train_*"${tag}"_embeddings.npz 2>/dev/null | head -1)
    [ -n "$emb" ] || { echo "!!! no embeddings for seed $seed"; continue; }
    .venv/bin/python benchmarks/p3_index/run_index.py \
        --embeddings "$emb" --manifest "$MANIFEST" --seed "$seed" --tag "$tag" \
        || echo "!!! retrieval failed for seed $seed"
done
echo "=== done $(date -Is) ==="
