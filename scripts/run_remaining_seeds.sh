#!/usr/bin/env bash
# The last single-seed results, brought up to three seeds.
#
# Three seeds now cover the coverage curve, the scaling curve, enrolment and the
# sub-centre confirmation. These four did not, and one of them is exposed: the
# episodic comparison is a single seed measured against a baseline that now has
# three, so any difference it shows could be seed noise and the paper cannot
# tell.
#
# Chimera is different in kind and does not take a seed. It analyses embeddings
# from a trained model, so a second reading means pointing it at the seed 1 and
# seed 2 head-to-head models, which already exist. That is analysis, not
# training, and it is cheap.
#
# ARM selects what runs here so the two machines can split the work.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
ARM="${ARM:-episodic}"
exec >> "logs/remaining_seeds_${ARM}.log" 2>&1
echo "=================================================================="
echo "=== $ARM started $(date -Is) ==="

GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

echo "waiting for the GPU"
for _ in $(seq 1 2880); do
    pgrep -f "train_encode[r]|run_scalin[g]" > /dev/null 2>&1 || break
    sleep 30
done

case "$ARM" in

episodic)
    # Episodic prototypical objective, the arm most exposed by being single
    # seed against a three-seed baseline.
    for seed in 1 2; do
        if ls results/p3_index_*c3epi_hold6_seed${seed}.json > /dev/null 2>&1; then
            echo "--- episodic seed $seed already done ---"; continue
        fi
        echo "--- episodic seed $seed $(date -Is) ---"
        SEED=$seed NHOLD=6 bash scripts/run_c3_episodic.sh \
            || echo "!!! episodic seed $seed failed"
    done
    ;;

dwell)
    # Dwell augmentation and the domain-gap sweep that reads from it. Both
    # currently rest on one seed, and the sweep is the evidence for the
    # augmentation section.
    for seed in 1 2; do
        for sigma in 0.8; do
            if ls results/domain_gap_sweep_dwellaug${sigma}_hold2000_seed${seed}.json \
                 > /dev/null 2>&1; then
                echo "--- dwell $sigma seed $seed already done ---"; continue
            fi
            echo "--- dwell sigma $sigma seed $seed $(date -Is) ---"
            SEED=$seed SIGMA=$sigma NHOLD=2000 bash scripts/run_dwell_aug.sh \
                || echo "!!! dwell $sigma seed $seed failed"
        done
    done
    ;;

chimera)
    # No training. Reruns the near-tie signature against the seed 1 and seed 2
    # models, which the head-to-head already produced.
    M=results/manifest_r1r2_1to24.npz
    for tag in h2h_strided_seed1 h2h_strided_seed2; do
        emb=$(ls -t results/p2_train_*"${tag}"_embeddings.npz 2>/dev/null | head -1)
        if [ -z "$emb" ]; then echo "!!! no embeddings for $tag"; continue; fi
        out="results/chimera_signature_${tag}.json"
        if [ -f "$out" ]; then echo "--- $tag already done ---"; continue; fi
        echo "--- chimera signature, $tag $(date -Is) ---"
        .venv/bin/python benchmarks/p6_ablations/chimera_signature.py \
            --embeddings "$emb" --manifest "$M" --out "$out" \
            || echo "!!! chimera failed for $tag"
    done
    ;;

*) echo "!!! unknown ARM $ARM"; exit 1 ;;
esac

echo "=== $ARM done $(date -Is) ==="
