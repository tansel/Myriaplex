#!/usr/bin/env bash
# Does normalising from a fixed region rescue the short window?
#
# Window normalisation is signal dependent. When the window is mostly barcode,
# the median and MAD carry the barcode, and dividing by them cancels part of
# the signal. Measured on DRB004: the between-barcode spread of the window
# median is 0.59 of the within-barcode spread at a 2,048 window and 0.09 at
# 16,384, and equal error rate tracks it, 0.1006 down to 0.0000.
#
# If that mechanism is right, taking the statistics from a fixed transcript
# region should rescue the short window, because the barcode's absolute
# current offset then survives normalisation.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }

MAN=${MAN:-results/manifest_drb004.npz}
REF=${REF:-8000:16000}
GPU=${GPU:-0}
SEEDS=${SEEDS:-0 1 2}
WINDOWS=${WINDOWS:-2048 4096}
# Reads must be long enough to contain the reference region, otherwise the
# statistics come from a truncated slice and the arms are not comparable.
MINLEN=${MINLEN:-$(( ${REF##*:} + 1000 ))}

for w in $WINDOWS; do
  for seed in $SEEDS; do
    for mode in window ref; do
      tag="normref_${mode}_w${w}_seed${seed}"
      if compgen -G "results/p2_train_*_${tag}.json" > /dev/null; then
        log "  $tag done"; continue
      fi
      extra=""
      [ "$mode" = "ref" ] && extra="--norm-ref $REF"
      log "--- $tag ---"
      CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
        benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MAN" --protocol cross_run \
        --window "$w" --skip 1000 --min-read-samples "$MINLEN" \
        --epochs 8 --seed "$seed" --tag "$tag" $extra 2>&1 | sed "s/^/    /"
      compgen -G "results/p2_train_*_${tag}.json" > /dev/null \
        || log "  !!! $tag produced no record"
    done
  done
done

log "  reference region $REF, reads filtered to >= $MINLEN samples"
log "=== comparison ==="
.venv/bin/python - <<'PY'
import glob, json, statistics as st
print(f"  {'window':>7s}  {'normalised from':16s} {'test EER':>18s}")
for w in (2048, 4096):
    for mode, desc in (("window", "the window"), ("ref", "samples 8k to 16k")):
        e = []
        for f in sorted(glob.glob(f"results/p2_train_*_normref_{mode}_w{w}_seed*.json")):
            d = json.load(open(f))
            v = d["result"]["test"]["verification"]
            if "eer" in v: e.append(float(v["eer"]))
        if not e:
            print(f"  {w:>7,}  {desc:16s} {'no records':>18s}"); continue
        sd = st.stdev(e) if len(e) > 1 else 0.0
        print(f"  {w:>7,}  {desc:16s} {st.mean(e):9.4f} +/- {sd:.4f}")
print()
print("  If reference normalisation rescues the short window, the window's own")
print("  statistics were cancelling the barcode, and the window-length effect")
print("  is preprocessing rather than information from the transcript.")
PY
log "=== done ==="
