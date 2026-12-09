#!/bin/bash
# Does a tighter window cost accuracy, and does it cut content leakage?
#
# The reported DNA run uses window 8192 skip 500, about 650 bases at R10.4.1,
# while the barcode is 24 nt or roughly 300 samples. Most of the window is
# insert. barcode_vs_content.py shows the encoder reads the barcode anyway, so
# this is not a correctness fix; it asks what a tighter window costs.
#
# The sweep chose 8192 on validation EER, but EER is not the reported metric.
# Top-1 retrieval against 96 centroids is an easier problem than pairwise
# verification, so a window that loses an order of magnitude in EER may lose
# very little top-1 agreement while seeing a quarter of the insert and running
# several times faster.
#
# One variable changes: the window. Same split, same labels (Dorado's calls),
# same 30 epochs, 500,000 training reads, batch 192, lr 3e-4, 8 workers. Run in
# sequence because the box has 8 cores and two jobs at 8 workers each thrash.
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"; PY="${PY:-$ROOT/.venv/bin/python}"
MAN="$ROOT/results/manifest_plasmid_rbk96.npz"
TRAIN="FBC27737_rep1,FBC27807_rep1"; VAL="FBC24981_rep2"; TEST="FBC27848_rep2"
NBC=96; MAXR=500000; SKIP=500; EPOCHS=30; SEED="${SEED:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
mkdir -p "$ROOT/logs"

for W in ${WINDOWS:-2048 4096}; do
  tag="dnawin${W}_seed${SEED}"
  echo "[$(date '+%F %H:%M:%S')] == window $W, skip $SKIP"

  if ls "$ROOT"/results/p2_train_*_"${tag}".json >/dev/null 2>&1; then
    echo "   already trained"
  else
    "$PY" benchmarks/p2_encoder/train_encoder.py --manifest "$MAN" \
      --seed "$SEED" --epochs "$EPOCHS" --window "$W" --skip "$SKIP" \
      --protocol named_runs --runs-train "$TRAIN" --runs-val "$VAL" \
      --runs-test "$TEST" --max-train-reads "$MAXR" --n-barcodes "$NBC" \
      --tag "$tag" > "$ROOT/logs/${tag}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "   TRAINING FAILED rc=$rc, see logs/${tag}.log"; tail -5 "$ROOT/logs/${tag}.log"; continue
    fi
    echo "   trained $(date '+%H:%M:%S')"
  fi

  CK=$(ls -t "$ROOT"/results/p2_train_*_"${tag}"_checkpoint.pt 2>/dev/null | head -1)
  if [ -z "$CK" ]; then echo "   no checkpoint, skipping the rest"; continue; fi

  SC="$ROOT/results/dna_win${W}_agreement_seed${SEED}.json"
  if [ -f "$SC" ]; then
    echo "   already scored"
  else
    "$PY" benchmarks/p7_dna/score_dna.py --checkpoint "$CK" --manifest "$MAN" \
      --index-runs "$TRAIN" --score-run "$TEST" --window "$W" --skip "$SKIP" \
      --per-class 300 --max-score 400000 --workers 6 --seed "$SEED" \
      --out "$SC" > "$ROOT/logs/${tag}_score.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "   SCORING FAILED rc=$rc"; tail -5 "$ROOT/logs/${tag}_score.log"; continue
    fi
    echo "   scored"
  fi

  "$PY" benchmarks/p7_dna/barcode_vs_content.py \
    --truth "$ROOT/results/dna_true_labels_FBC27848.tsv.gz" \
    --extra-truth "$ROOT/results/dna_true_labels_FBC27737.tsv.gz" \
                  "$ROOT/results/dna_true_labels_FBC27807.tsv.gz" \
    --predictions "$SC" \
    --out "$ROOT/results/dna_barcode_vs_content_win${W}_seed${SEED}.json" \
    > "$ROOT/logs/${tag}_content.log" 2>&1 \
    && echo "   content control done" || echo "   content control FAILED"
done

echo "[$(date '+%F %H:%M:%S')] WINDOW_TIGHTEN_DONE"
