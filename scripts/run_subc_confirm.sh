#!/usr/bin/env bash
# Confirm, or fail to confirm, that one sub-centre beats three.
#
# At seed 0, subc1 gave val EER 0.2461 against the baseline's 0.2708. That is
# 0.0165, which is larger than the spread of the other ten arms but well inside
# the 0.0724 that separates two held-out runs. So it is an observation, not a
# result, and one more seed of subc1 alone would not change that: comparing
# three seeds of one arm against one seed of the other tells you very little.
#
# Both arms therefore get seeds 1 and 2, giving three seeds each. The two
# machines split the work: whichever arm this is invoked with runs here.
#
# ARM=subc1 adds --subcenters 1. ARM=baseline adds nothing and reproduces the
# deployed configuration, which is what subc1 has to beat.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
ARM="${ARM:-subc1}"
exec >> "logs/subc_confirm_${ARM}.log" 2>&1
echo "=================================================================="
echo "=== $ARM confirmation started $(date -Is) ==="

SEEDS="${SEEDS:-1 2}"
EPOCHS="${EPOCHS:-20}"
CAP="${CAP:-200000}"
GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

MANIFEST="${MANIFEST:-results/manifest_r1r2_all_nvme.npz}"
[ -f "$MANIFEST" ] || MANIFEST=results/manifest_r1r2_all.npz
[ -f "$MANIFEST" ] || { echo "!!! no manifest"; exit 1; }
echo "manifest $MANIFEST"

TRAIN_RUNS=GNXM190404,GNXM192405,GNXM194412,GNXM195413
VAL_RUNS=GNXM375544
TEST_RUNS=GNXM374544

case "$ARM" in
  subc1)    FLAGS="--subcenters 1" ;;
  baseline) FLAGS="" ;;
  *)        echo "!!! unknown ARM $ARM"; exit 1 ;;
esac

echo "waiting for the GPU"
for _ in $(seq 1 2880); do
    pgrep -f "train_encode[r]|run_scalin[g]" > /dev/null 2>&1 || break
    sleep 30
done

for seed in $SEEDS; do
    tag="hp_${ARM}_seed${seed}"
    if ls results/p2_train_*"${tag}".json > /dev/null 2>&1; then
        echo "--- $ARM seed $seed already done ---"; continue
    fi
    echo
    echo "--- $ARM seed $seed $(date -Is) ---"
    # shellcheck disable=SC2086
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MANIFEST" --protocol named_runs \
        --runs-train "$TRAIN_RUNS" --runs-val "$VAL_RUNS" --runs-test "$TEST_RUNS" \
        --n-barcodes 0 --seed "$seed" --epochs "$EPOCHS" \
        --max-train-reads "$CAP" $FLAGS --tag "$tag" \
        || echo "!!! $ARM seed $seed failed"
done

echo "=== $ARM confirmation done $(date -Is) ==="
