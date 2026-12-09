#!/usr/bin/env bash
# The whole RNA004 analysis, unattended.
#
# Question it answers: does the method work on current chemistry and an official
# barcode kit, and does the run-to-run finding replicate on data nobody here
# produced? Everything in the paper so far is RNA002, one barcode set, one lab.
#
# Four phases, each gated on the last. Records are written per phase so a stop
# partway still leaves usable results.
#
#   1 window scan   the window cannot be assumed to carry over from RNA002, and
#                   the first six arms showed the assumption was wrong in the
#                   opposite direction to the one predicted: longer windows won
#                   monotonically and the RNA002 setting of 1000/8192 beat the
#                   4096 proposed from a samples-per-base argument. Where
#                   barcodes differ most is not the same question as how much
#                   signal the encoder should see.
#                   The original reasoning was: RNA004 runs at
#                   4000 Hz and about 130 bases/s, 30.8 samples per base against
#                   43.0, and the variance scan puts the discriminative region
#                   near samples 1,500 to 3,500. Six candidates, short training,
#                   pick on validation EER. Getting this wrong once before gave
#                   0.073 training accuracy against 0.730.
#   2 full training three seeds at the chosen window, cross_run: one flow cell
#                   trains, the other tests. Validation is carved from the
#                   training run, so it is not run-disjoint, which the split
#                   records. named_runs was tried first and assigns whole runs
#                   without carving, leaving val empty and the window
#                   selectable only on test, which is the thing this paper
#                   argues against.
#   3 evaluation    index and query cross-run, plus the rejection analysis
#                   against Dorado's declined reads.
#   4 write-up      one JSON gathering the lot.
#
# Labels are Dorado's calls. Every barcode in a flow cell is the same biological
# sample, so no independent ground truth exists and accuracy here means
# agreement with Dorado. That is fine for phases 1 and 2, which ask whether the
# signal is learnable at all, and for the run-to-run comparison, which needs
# labels that are consistent rather than correct.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs results
exec >>logs/rna004_analysis.log 2>&1
say() { echo "[$(date -Is)] $*"; }

PY=.venv/bin/python
MAN=results/manifest_drb004.npz
DEV="${DEV:-cuda:0}"
EPOCHS_SCAN="${EPOCHS_SCAN:-4}"
EPOCHS_FULL="${EPOCHS_FULL:-16}"

[ -f "$MAN" ] || { say "!!! no manifest at $MAN"; exit 1; }

say "=================================================================="
say "=== RNA004 analysis starting ==="
bash scripts/gpu_power_interlock.sh "${DEV##*:}" || { say "!!! another card is busy"; exit 1; }

# ---- phase 1: window scan -------------------------------------------------
say "=== phase 1: window scan, ${EPOCHS_SCAN} epochs per arm ==="
# skip=0/window=8192 is the RNA002 setting, kept as a control so the scan can
# show what carrying it over unchanged would have cost.
# 12288 and 16384 were added after the first six came back monotone in window
# length, with 8192 best. Stopping at 8192 would have picked the RNA002 value by
# coincidence rather than by measurement. Median read here is 22,023 samples so
# both fit.
for spec in "1000:4096" "500:4096" "1000:2048" "1500:2048" "1000:8192" "0:8192" \
            "1000:12288" "1000:16384"; do
  skip="${spec%%:*}"; win="${spec##*:}"
  tag="rna004_scan_s${skip}_w${win}"
  if ls results/p2_train_*"${tag}".json >/dev/null 2>&1; then
    say "  $tag already done, skipping"; continue
  fi
  say "--- skip $skip window $win ---"
  $PY benchmarks/p2_encoder/train_encoder.py \
      --manifest "$MAN" --protocol cross_run \
      --window "$win" --skip "$skip" \
      --epochs "$EPOCHS_SCAN" --seed 0 --tag "$tag" \
      || say "  !!! $tag failed"
done

say "=== choosing the window ==="
BEST=$($PY scripts/pick_rna004_window.py --pattern "results/p2_train_*rna004_scan_*.json") || {
  say "!!! could not choose a window"; exit 1; }
SKIP="${BEST%%:*}"; WIN="${BEST##*:}"
say "  chosen: skip $SKIP window $WIN"

# ---- phase 2: full training ----------------------------------------------
say "=== phase 2: three seeds at skip $SKIP window $WIN, ${EPOCHS_FULL} epochs ==="
for seed in 0 1 2; do
  tag="rna004_full_seed${seed}"
  if ls results/p2_train_*"${tag}".json >/dev/null 2>&1; then
    say "  seed $seed already done, skipping"; continue
  fi
  say "--- seed $seed ---"
  $PY benchmarks/p2_encoder/train_encoder.py \
      --manifest "$MAN" --protocol cross_run \
      --window "$WIN" --skip "$SKIP" \
      --epochs "$EPOCHS_FULL" --seed "$seed" --tag "$tag" \
      || say "  !!! seed $seed failed"
done

# ---- phase 3: evaluation --------------------------------------------------
say "=== phase 3: index and query, cross-run ==="
for seed in 0 1 2; do
  emb=$(ls -t results/p2_train_*rna004_full_seed${seed}_embeddings.npz 2>/dev/null | head -1)
  [ -n "$emb" ] || { say "  seed $seed has no embeddings, skipping"; continue; }
  # Only four barcodes here, so holding six out of the index is impossible.
  # Hold out one, which is the largest open-set test this vocabulary allows.
  $PY benchmarks/p3_index/run_index.py \
      --embeddings "$emb" --manifest "$MAN" \
      --n-holdout 1 --seed "$seed" \
      --k-shots "1,4,16,0" || say "  !!! index seed $seed failed"
done

# ---- phase 4: gather ------------------------------------------------------
say "=== phase 4: gathering ==="
$PY scripts/summarise_rna004.py || say "  !!! summary failed"
say "=== RNA004 analysis done ==="
