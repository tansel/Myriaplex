#!/usr/bin/env bash
# compgen needs bash, not sh.
# The resampling ablation the Methods section promises and has never run.
#
# Claim under test: preserving dwell time matters, so resampling the window to
# a fixed length should cost accuracy. If it does not, the claim comes out of
# Methods rather than staying there unsupported.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }

MAN=${MAN:-results/manifest_r1r2_1to24.npz}
GPU=${GPU:-0}   # selected with CUDA_VISIBLE_DEVICES; the trainer has no --device flag
SEEDS=${SEEDS:-0 1 2}

for seed in $SEEDS; do
  for arm in dwell_preserved resampled; do
    tag="resample_${arm}_seed${seed}"
    if compgen -G "results/p2_train_*_${tag}.json" > /dev/null; then
      log "  $tag already done"
      continue
    fi
    extra=""
    [ "$arm" = "resampled" ] && extra="--resample"
    log "--- $tag ---"
    CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
      benchmarks/p2_encoder/train_encoder.py \
      --manifest "$MAN" --protocol cross_run \
      --window 8192 --skip 1000 --epochs 8 --seed "$seed" \
      --tag "$tag" $extra 2>&1 | sed "s/^/    /"
    compgen -G "results/p2_train_*_${tag}.json" > /dev/null \
      || log "  !!! $tag produced no record"
  done
done

log "=== comparison ==="
.venv/bin/python - <<'PY'
import glob, json, statistics as st
def grab(pat):
    out = []
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        e = d.get("val_eer") or d.get("results", {}).get("val_eer")
        h = d.get("history") or []
        if e is None and h:
            e = h[-1].get("val_eer")
        a = d.get("train_acc") or (h[-1].get("train_acc") if h else None)
        if e is not None:
            out.append((float(e), float(a) if a is not None else float("nan")))
    return out
print(f"  {'arm':20s} {'val EER':>18s} {'train acc':>12s}  n")
for arm, name in (("dwell_preserved", "dwell preserved"),
                  ("resampled", "resampled to fixed")):
    v = grab(f"results/p2_train_*_resample_{arm}_seed*.json")
    if not v:
        print(f"  {name:20s} {'no records':>18s}")
        continue
    e = [x[0] for x in v]; a = [x[1] for x in v]
    sd = st.stdev(e) if len(e) > 1 else 0.0
    print(f"  {name:20s} {st.mean(e):9.4f} +/- {sd:.4f} {st.mean(a):12.4f}  {len(v)}")
PY
log "=== done ==="
