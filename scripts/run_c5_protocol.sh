#!/usr/bin/env bash
# C5: does a read-level split report an accuracy the method does not have?
#
# This is the only one of the five claims with no evidence at all, and it is the
# one that generalises beyond this tool: SeqTagger and WarpDemuX are evaluated
# under the same conventions, so if read-level splits inflate here they inflate
# there.
#
# Designed so the result cannot be argued away. One model per seed, evaluated
# two ways:
#
#   val   held-out READS from the training runs, the number a read-level split
#         would report
#   test  whole replicate 2 runs the encoder never saw, the defensible number
#
# Training two separate models and comparing them would leave the gap open to
# being a training fluctuation. Identical weights removes that objection: the
# only thing that differs is which reads the number is computed over.
#
# Three seeds, because this would be a headline claim and the project requires
# three for any headline number.
#
# Unattended: detached, resumable, each seed skipped if its record exists, and
# it waits for whatever is already on the GPU rather than contending with it.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
exec >> logs/c5_protocol.log 2>&1
echo "=================================================================="
echo "=== C5 protocol study started $(date -Is) ==="

SEEDS="${SEEDS:-0 1 2}"
EPOCHS="${EPOCHS:-20}"
CAP="${CAP:-200000}"
MANIFEST="${MANIFEST:-results/manifest_r1r2_all.npz}"
GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

TRAIN_RUNS=GNXM190404,GNXM192405,GNXM194412,GNXM195413
TEST_RUNS=GNXM374544,GNXM375544,GNXM382545,GNXM385546

[ -f "$MANIFEST" ] || { echo "!!! $MANIFEST missing"; exit 1; }

# Wait for the GPU to be free rather than fighting whatever is on it. Bracket in
# the pattern so pgrep does not match this script's own command line, which is a
# mistake already made twice today.
echo "waiting for the GPU to be free"
for _ in $(seq 1 720); do
    pgrep -f "train_encode[r]|run_scalin[g]" > /dev/null 2>&1 || break
    sleep 30
done
if pgrep -f "train_encode[r]|run_scalin[g]" > /dev/null 2>&1; then
    echo "!!! GPU still busy after six hours, not starting"
    exit 1
fi
echo "GPU free $(date -Is)"

for seed in $SEEDS; do
    tag="c5_paired_seed${seed}"
    if ls results/p2_train_*"${tag}".json > /dev/null 2>&1; then
        echo "--- seed $seed already done ---"
        continue
    fi
    echo
    echo "--- seed $seed $(date -Is) ---"
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MANIFEST" \
        --protocol paired_protocol \
        --runs-train "$TRAIN_RUNS" \
        --runs-test "$TEST_RUNS" \
        --n-barcodes 0 \
        --seed "$seed" \
        --epochs "$EPOCHS" \
        --max-train-reads "$CAP" \
        --tag "$tag" \
        || echo "!!! seed $seed failed, continuing"
done

echo
echo "--- collecting $(date -Is) ---"
.venv/bin/python benchmarks/p6_ablations/collect_c5.py || echo "!!! collection failed"
echo "=== C5 protocol study done $(date -Is) ==="
