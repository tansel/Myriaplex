#!/usr/bin/env bash
# Twelve training runs, one factor changed at a time, tuned honestly.
#
# The point of the design is the split, not the search. Until now every
# hyperparameter would have been chosen on a validation set carved out of the
# training flow cell, which tells you nothing about the thing that is actually
# hard here: transferring across flow cells. And choosing on the test run is the
# inflation C5 exists to condemn.
#
# The eight runs make a clean three way split possible:
#
#   train   all four replicate 1 runs, 92 barcodes
#   val     GNXM375544, replicate 2, barcodes 25 to 48
#   test    GNXM374544, replicate 2, barcodes 1 to 24
#
# Val and test are different flow cells from training and from each other, so a
# value picked on val has never seen the run it gets judged on. Test is also the
# same run the head to head already uses, so the numbers stay comparable.
#
# One caveat that no split can fix: within replicate 1 each barcode appears in
# exactly one run, so the encoder never sees the same barcode on two flow cells
# during training. The confound is in how the data was generated.
#
# One factor at a time around a baseline, rather than a grid. Twelve runs buys
# either a coarse grid over two things or a clean reading of eleven, and with
# no prior on any of them the clean reading is worth more.
#
# Unattended by design: detached, resumable, each arm skipped if its record
# exists, and a machine filter so two boxes can share the list without
# coordinating.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs

HALF="${HALF:-all}"          # all | a | b, for splitting across two machines
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-20}"
CAP="${CAP:-200000}"         # training reads per arm, so arms are matched
MANIFEST="${MANIFEST:-results/manifest_r1r2_all.npz}"
# Selected with CUDA_VISIBLE_DEVICES rather than a flag, because the config
# names cuda:0 and remapping the visible set is the one way to redirect that
# needs no change to the config each arm reads.
GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

TRAIN_RUNS=GNXM190404,GNXM192405,GNXM194412,GNXM195413
VAL_RUNS=GNXM375544
TEST_RUNS=GNXM374544

exec >> "logs/hp_sweep_${HALF}.log" 2>&1
echo "=================================================================="
echo "=== hyperparameter sweep half=$HALF started $(date -Is) ==="
echo "manifest $MANIFEST, CUDA_VISIBLE_DEVICES=$GPU, cap $CAP, epochs $EPOCHS, seed $SEED"

[ -f "$MANIFEST" ] || { echo "!!! $MANIFEST missing"; exit 1; }

# name | half | extra flags. The baseline carries no overrides at all, so it is
# exactly the current configuration and every other arm is one step from it.
ARMS=(
  "baseline|a|"
  "dropout0.1|a|--dropout 0.1"
  "dropout0.2|a|--dropout 0.2"
  "wd0.15|a|--weight-decay 0.15"
  "wd0.01|a|--weight-decay 0.01"
  "margin0.35|a|--margin 0.35"
  "margin0.1|b|--margin 0.1"
  "subc1|b|--subcenters 1"
  "subc6|b|--subcenters 6"
  "dwell0.8|b|--dwell-sigma 0.8"
  "lr1e-4|b|--lr 0.0001"
  "epochs40|b|--epochs-override 40"
)

for entry in "${ARMS[@]}"; do
    IFS="|" read -r name half flags <<< "$entry"
    [ "$HALF" != "all" ] && [ "$HALF" != "$half" ] && continue

    tag="hp_${name}_seed${SEED}"
    if ls results/p2_train_*"${tag}".json > /dev/null 2>&1; then
        echo "--- $name already done, skipping ---"
        continue
    fi

    # epochs40 is the only arm that changes the schedule length, and it does so
    # through the same flag the others use for everything else.
    ep="$EPOCHS"
    if [[ "$flags" == *"--epochs-override"* ]]; then
        ep=$(echo "$flags" | sed -n 's/.*--epochs-override \([0-9]*\).*/\1/p')
        flags=""
    fi

    echo
    echo "--- $name  epochs=$ep  flags='${flags}'  $(date -Is) ---"
    # shellcheck disable=SC2086
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MANIFEST" \
        --protocol named_runs \
        --runs-train "$TRAIN_RUNS" \
        --runs-val "$VAL_RUNS" \
        --runs-test "$TEST_RUNS" \
        --n-barcodes 0 \
        --seed "$SEED" \
        --epochs "$ep" \
        --max-train-reads "$CAP" \
        $flags \
        --tag "$tag" \
        || echo "!!! $name failed, continuing with the rest"
done

echo
echo "--- collecting $(date -Is) ---"
.venv/bin/python benchmarks/p6_ablations/collect_hp_sweep.py --seed "$SEED" \
    || echo "!!! collection failed"
echo "=== hyperparameter sweep half=$HALF done $(date -Is) ==="
