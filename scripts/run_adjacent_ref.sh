#!/usr/bin/env bash
# Contamination or drift? The adjacent-region control separates them.
#
# A 2,048 window at skip 1,000 sits inside the barcode, which ends near 3,500.
# Normalising it from its own statistics gives 0.2278 EER. Normalising from a
# distant region, samples 8,000 to 16,000, gives 0.4758, near chance. Two
# explanations fit that pair and they differ in what to do about it.
#
#   Contamination. The window's own statistics carry the barcode, so dividing
#   by them cancels part of it. Predicts that any uncontaminated reference
#   helps, near or far.
#
#   Within-read drift. The pore's baseline moves over a read, so statistics
#   from 8,000 samples away do not describe the window. Predicts that a nearby
#   uncontaminated reference works and a distant one does not.
#
# The adjacent region starts just past the barcode and is the same length as
# the window, so it is uncontaminated and local. If it rescues the short
# window, drift is the mechanism. If it fails like the distant one, neither
# account survives and the effect is something else.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }

MAN=${MAN:-results/manifest_drb004.npz}
WINDOW=${WINDOW:-2048}
SKIP=${SKIP:-1000}
ADJACENT=${ADJACENT:-3600:5648}
GPU=${GPU:-0}
SEEDS=${SEEDS:-0 1 2}
MINLEN=${MINLEN:-7000}

for seed in $SEEDS; do
  tag="adjref_w${WINDOW}_seed${seed}"
  if compgen -G "results/p2_train_*_${tag}.json" > /dev/null; then
    log "  $tag done"; continue
  fi
  log "--- $tag: normalising from $ADJACENT, just past the barcode ---"
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
    benchmarks/p2_encoder/train_encoder.py \
    --manifest "$MAN" --protocol cross_run \
    --window "$WINDOW" --skip "$SKIP" --min-read-samples "$MINLEN" \
    --norm-ref "$ADJACENT" --epochs 8 --seed "$seed" --tag "$tag" \
    2>&1 | sed "s/^/    /"
  compgen -G "results/p2_train_*_${tag}.json" > /dev/null \
    || log "  !!! $tag produced no record"
done

log "=== the three normalisation sources, window $WINDOW ==="
.venv/bin/python - "$WINDOW" <<'PY'
import glob, json, statistics as st, sys
w = sys.argv[1]
rows = [(f"results/p2_train_*_normref_window_w{w}_seed*.json", "the window itself", "local, contaminated"),
        (f"results/p2_train_*_adjref_w{w}_seed*.json",        "adjacent, 3.6k to 5.6k", "local, clean"),
        (f"results/p2_train_*_normref_ref_w{w}_seed*.json",   "distant, 8k to 16k", "far, clean")]
print(f"  {'normalised from':24s} {'test EER':>18s}   character")
got = {}
for pat, name, char in rows:
    e = []
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        v = d["result"]["test"]["verification"]
        if "eer" in v: e.append(float(v["eer"]))
    if not e:
        print(f"  {name:24s} {'no records':>18s}   {char}"); continue
    got[name] = st.mean(e)
    sd = st.stdev(e) if len(e) > 1 else 0.0
    print(f"  {name:24s} {st.mean(e):9.4f} +/- {sd:.4f}   {char}")
print()
a, s_, d = got.get("adjacent, 3.6k to 5.6k"), got.get("the window itself"), got.get("distant, 8k to 16k")
if a is not None and s_ is not None and d is not None:
    if a <= s_ + 0.02:
        print("  The adjacent reference works where the distant one does not, so the")
        print("  cost is within-read drift rather than contamination.")
    elif a >= d - 0.05:
        print("  The adjacent reference fails like the distant one, so neither")
        print("  contamination nor drift accounts for it and the window's own")
        print("  statistics are doing something else.")
    else:
        print("  The adjacent reference lands between the two, so both effects")
        print("  contribute and neither alone explains the window-length curve.")
PY
log "=== done ==="
