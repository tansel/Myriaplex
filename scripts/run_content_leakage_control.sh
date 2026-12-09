#!/usr/bin/env bash
# Is the encoder reading the barcode, or the RNA behind it?
#
# Raised by Tansel and the window scan already hints at it. If the barcode
# occupies roughly samples 1,500 to 3,500 in RNA004, a window of 4096 should
# capture it, yet extending to 8192 improved validation EER from 0.0217 to
# 0.0033. Something outside the barcode is carrying information.
#
# Two things could be doing that, and they have different consequences.
#
#   context   more signal around the barcode helps the encoder locate and
#             normalise it. Benign.
#   content   the transcript, poly(A) tail or library batch effects differ
#             systematically between barcodes, and the encoder identifies the
#             library rather than the barcode. Not benign: on DRB004 the same
#             four barcoded libraries were loaded on both flow cells, so a
#             library-specific artefact transfers across the cross-run split
#             and inflates the result without any barcode being read.
#
# The control: train on a window that starts well after the barcode has ended.
# If the classes still separate, the encoder can identify them without ever
# seeing the barcode, and every number from the normal window is suspect.
#
#   post_bc   skip 6000, window 8192. Starts 2,500 samples past the measured
#             end of the discriminative region.
#   far_bc    skip 12000, window 8192. Deep into the transcript.
#
# A high EER on both is the reassuring outcome. Anything close to the normal
# window's 0.0033 means we are measuring the library.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec >>logs/content_leakage.log 2>&1
say() { echo "[$(date -Is)] $*"; }
PY=.venv/bin/python

say "=== waiting for the main analysis to finish ==="
while pgrep -f "run_rna004_analysi[s]" >/dev/null; do sleep 120; done
say "GPU free"

say "=== RNA004 content leakage control ==="
for spec in "6000:8192:post_bc" "12000:8192:far_bc"; do
  skip="${spec%%:*}"; rest="${spec#*:}"; win="${rest%%:*}"; name="${rest##*:}"
  tag="rna004_ctrl_${name}_s${skip}_w${win}"
  if ls results/p2_train_*"${tag}".json >/dev/null 2>&1; then
    say "  $tag done, skipping"; continue
  fi
  say "--- $name: skip $skip window $win ---"
  $PY benchmarks/p2_encoder/train_encoder.py \
      --manifest results/manifest_drb004.npz --protocol cross_run \
      --window "$win" --skip "$skip" --epochs 4 --seed 0 --tag "$tag" \
      || say "  !!! $tag failed"
done

# The same question applies to the RNA002 work, and there it is sharper. Each
# SCBC barcode is ligated to a different curlcake construct, so the transcript
# content genuinely differs by barcode by design. That is what makes ground
# truth possible and it is also exactly what an encoder could learn instead of
# the barcode.
say "=== RNA002 content leakage control ==="
MAN002=results/manifest_r1r2_1to24.npz
if [ -f "$MAN002" ]; then
  for spec in "10000:8192:post_bc" "16000:8192:far_bc"; do
    skip="${spec%%:*}"; rest="${spec#*:}"; win="${rest%%:*}"; name="${rest##*:}"
    tag="rna002_ctrl_${name}_s${skip}_w${win}"
    if ls results/p2_train_*"${tag}".json >/dev/null 2>&1; then
      say "  $tag done, skipping"; continue
    fi
    say "--- $name: skip $skip window $win ---"
    $PY benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MAN002" --protocol cross_run \
        --window "$win" --skip "$skip" --epochs 4 --seed 0 --tag "$tag" \
        || say "  !!! $tag failed"
  done
else
  say "  $MAN002 not on this machine, RNA002 control not run here"
fi

say "=== summary ==="
$PY scripts/summarise_leakage_control.py || say "  !!! summary failed"
say "=== done ==="
