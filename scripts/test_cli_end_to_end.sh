#!/usr/bin/env bash
# Does the CLI the paper documents actually work? Build an index, inspect it,
# drop a barcode, inspect it again, then demux reads against it.
#
# The Availability section claims these commands exist and do what they say.
# That claim gets tested rather than asserted.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }

CK=${CK:-results/p2_train_20260812T163106Z_h2h_strided_seed1_checkpoint.pt}
MAN=${MAN:-results/manifest_r1r2_1to24.npz}
OUT=${OUT:-/tmp/cli_test}
GPU=${GPU:-0}
mkdir -p "$OUT"

run() {
  log "--- $* ---"
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python -m myriaplex.cli "$@" 2>&1 | sed "s/^/    /"
  return "${PIPESTATUS[0]}"
}

log "=== index build ==="
run index build --manifest "$MAN" --checkpoint "$CK" \
    --max-per-barcode 200 --out "$OUT/idx.npz" || log "  !!! build failed"

log "=== index show ==="
run index show --index "$OUT/idx.npz" || log "  !!! show failed"

log "=== index drop ==="
first=$(.venv/bin/python -c "
from myriaplex.index import ReferenceIndex
print(ReferenceIndex.load('$OUT/idx.npz').names[0])
" 2>/dev/null)
if [ -n "$first" ]; then
  run index drop --index "$OUT/idx.npz" --name "$first" --out "$OUT/idx_dropped.npz" \
    || log "  !!! drop failed"
  run index show --index "$OUT/idx_dropped.npz" || log "  !!! show after drop failed"
else
  log "  !!! could not read a barcode name from the index"
fi

log "=== demux ==="
run demux --manifest "$MAN" --index "$OUT/idx.npz" --checkpoint "$CK" \
    --max-reads 2000 --out "$OUT/calls.tsv" || log "  !!! demux failed"
if [ -s "$OUT/calls.tsv" ]; then
  log "  calls.tsv: $(wc -l < "$OUT/calls.tsv") lines"
  head -3 "$OUT/calls.tsv" | sed "s/^/    /"
else
  log "  !!! demux produced no calls"
fi

log "=== done ==="
