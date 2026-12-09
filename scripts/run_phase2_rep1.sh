#!/usr/bin/env bash
# Phase 2 on DeePlexiCon replicate 1, start to finish, unattended.
#
#   stage   copy the fast5 off the NTFS disk onto local NVMe, because random
#           access through ntfs-3g is what makes scanning and training crawl
#   scan    build the manifest with per-read labels
#   train   cross-run split, three seeds
#
# Every step is skipped if its output already exists, so re-running after an
# interruption picks up rather than starting over.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
LOG=logs/phase2_rep1.log
exec >> "$LOG" 2>&1
echo "=================================================================="
echo "=== phase 2 on replicate 1 started $(date -Is) ==="

DPX=/media/tansel/PHEAVEN2/Dev/nanopore/James/deeplexicon
SRC="$DPX/eva/data"
STAGE=data/dpx_rep1
EPOCHS="${EPOCHS:-20}"
SEEDS="${SEEDS:-0 1 2}"

# ---- stage ---------------------------------------------------------------
echo "--- staging to local disk ---"
mkdir -p "$STAGE/labels"
cp -n "$DPX"/Eva96Barcodes/label/SCBC_training_*.binned.tsv "$STAGE/labels/" 2>/dev/null

stage_run() {
    local name="$1" src="$2"
    local dst="$STAGE/$name"
    if [ -d "$dst" ] && [ "$(ls "$dst"/*.fast5 2>/dev/null | wc -l)" -gt 0 ] \
       && [ "$(ls "$dst"/*.fast5 2>/dev/null | wc -l)" -eq "$(ls "$src"/*.fast5 2>/dev/null | wc -l)" ]; then
        echo "  $name already staged ($(ls "$dst"/*.fast5 | wc -l) files)"
        return
    fi
    mkdir -p "$dst"
    echo "  staging $name from $src"
    rsync -a --info=name0 "$src"/*.fast5 "$dst"/ && echo "  $name done: $(ls "$dst"/*.fast5 | wc -l) files"
}

stage_run GNXM190404 "$SRC/GNXM190404"
stage_run GNXM192405 "$SRC/GNXM192405"
stage_run GNXM195413 "$SRC/GNXM195413"
stage_run GNXM194412 "$SRC/GNXM194412/SCBC_training_49to72/20210804_0149_X2_FAQ59570_407ae66b/fast5_pass"

echo "staged size: $(du -sh "$STAGE" | cut -f1)"

# ---- scan ----------------------------------------------------------------
if [ -f results/manifest_rep1.npz ]; then
    echo "--- manifest already built, skipping scan ---"
else
    echo "--- building manifest $(date -Is) ---"
    .venv/bin/python benchmarks/p2_encoder/build_manifest_rep1.py \
        --data-base "$STAGE" --label-base "$STAGE/labels" \
        --out results/manifest_rep1.npz
fi

if [ ! -f results/manifest_rep1.npz ]; then
    echo "!!! manifest build failed, stopping"
    exit 1
fi

# ---- train ---------------------------------------------------------------
for seed in $SEEDS; do
    if ls results/p2_train_*rep1_seed${seed}.json > /dev/null 2>&1; then
        echo "--- seed $seed already done, skipping ---"
        continue
    fi
    echo "--- training seed $seed, $EPOCHS epochs, $(date -Is) ---"
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --manifest results/manifest_rep1.npz \
        --protocol cross_run \
        --n-barcodes 0 \
        --seed "$seed" \
        --epochs "$EPOCHS" \
        --tag "rep1_seed${seed}"
done

echo "=== phase 2 on replicate 1 done $(date -Is) ==="
ls -la results/p2_train_*rep1* 2>/dev/null
