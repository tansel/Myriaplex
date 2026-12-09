#!/bin/bash
# Train the DNA encoder on plasmid identity instead of Dorado's calls.
#
# The model trained on Dorado reaches 0.9909 against plasmid identity while
# Dorado itself reaches 0.9914, and it agrees with Dorado on 0.9995 of reads
# (the 14,177 reads of Table 9).
# Almost all of its error is shared with its teacher. This trains the same
# architecture, same hyperparameters, same split, on labels derived from what
# the molecule is rather than what Dorado called it.
#
# barcode69 and barcode75 are excluded. 93% of barcode69's reads carry plasmid
# 75 on every flow cell and the two references share no k-mers, so the
# published pairing is wrong for that entry and two barcodes claim one plasmid.
# Training on it would teach barcode69's signal to predict barcode75.
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"; PY="${PY:-$ROOT/.venv/bin/python}"
MAN="$ROOT/results/manifest_plasmid_aligned.npz"
TRAIN="FBC27737_rep1,FBC27807_rep1"; VAL="FBC24981_rep2"; TEST="FBC27848_rep2"
NBC="${NBC:-94}"; MAXR="${MAXR:-500000}"; W=8192; S=500
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
mkdir -p "$ROOT/logs"

while ! ls "$ROOT"/results/dna_true_labels_FBC24981.tsv.gz >/dev/null 2>&1; do
  echo "  waiting for the validation flow cell labels"; sleep 180
done

if [ ! -f "$MAN" ]; then
  echo "  building the manifest"
  "$PY" benchmarks/p7_dna/build_manifest_aligned_labels.py \
    --data-root /media/tansel/FastData/plasmid_2025.04 \
    --flowcells FBC27737_rep1 FBC27807_rep1 FBC24981_rep2 FBC27848_rep2 \
    --out "$MAN" || { echo "  manifest FAILED"; exit 1; }
fi

for seed in ${SEEDS:-0 1 2}; do
  if ls "$ROOT"/results/p2_train_*_dnaaligned_seed${seed}.json >/dev/null 2>&1; then
    echo "  seed $seed already trained"; continue
  fi
  echo "  training seed $seed on alignment labels  $(date '+%H:%M:%S')"
  "$PY" benchmarks/p2_encoder/train_encoder.py --manifest "$MAN" \
    --seed "$seed" --window "$W" --skip "$S" --protocol named_runs \
    --runs-train "$TRAIN" --runs-val "$VAL" --runs-test "$TEST" \
    --max-train-reads "$MAXR" --n-barcodes "$NBC" \
    --tag "dnaaligned_seed${seed}" \
    > "$ROOT/logs/dna_aligned_seed${seed}.log" 2>&1 \
    && echo "    done $(date '+%H:%M:%S')" || { echo "    FAILED"; exit 1; }

  CK=$(ls -t "$ROOT"/results/p2_train_*_dnaaligned_seed${seed}_checkpoint.pt | head -1)
  echo "  scoring seed $seed"
  "$PY" benchmarks/p7_dna/score_dna.py \
    --checkpoint "$CK" --manifest "$MAN" \
    --index-runs "$TRAIN" --score-run "$TEST" \
    --window "$W" --skip "$S" --per-class 300 --max-score 400000 --workers 6 \
    --seed "$seed" --out "$ROOT/results/dna_aligned_agreement_seed${seed}.json" \
    > "$ROOT/logs/dna_aligned_score_seed${seed}.log" 2>&1 \
    && echo "    scored" || echo "    scoring FAILED"
done
echo ALIGNED_TRAINING_DONE
