#!/usr/bin/env bash
# Transcript matching, with everything else held equal.
#
# Two earlier attempts at this comparison were confounded. The first differed
# in training set size, 64,844 against 303,260. The second fixed size but
# differed in label quality, 28.4% against 100% of reads at Dorado score 1.0.
# These two arms are matched on read count, per-barcode balance, label
# confidence and alignment status, so the only difference is whether reads were
# equalised across genomic regions.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }
GPU=${GPU:-1}

for spec in "tmatched_hc:results/manifest_drb004_tmatched_hc.npz" \
            "control_hc:results/manifest_drb004_control_hc.npz"; do
  name="${spec%%:*}"; man="${spec#*:}"
  for seed in 0 1 2; do
    tag="${name}_seed${seed}"
    if compgen -G "results/p2_train_*_${tag}.json" > /dev/null; then log "  $tag done"; continue; fi
    log "--- $tag ---"
    CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
      benchmarks/p2_encoder/train_encoder.py \
      --manifest "$man" --protocol cross_run --window 8192 --skip 1000 \
      --epochs 8 --seed "$seed" --tag "$tag" 2>&1 | sed "s/^/    /"
  done
done

log "=== the matched comparison ==="
.venv/bin/python - <<'PY'
import glob, json, statistics as st
def grab(p):
    e=[]
    for f in sorted(glob.glob(p)):
        v=json.load(open(f))["result"]["test"]["verification"]
        if "eer" in v: e.append(float(v["eer"]))
    return e
c=grab("results/p2_train_*_control_hc_seed*.json")
t=grab("results/p2_train_*_tmatched_hc_seed*.json")
print(f"  {'arm':40s} {'test EER':>18s}")
if c: print(f"  {'unmatched on transcript, 11,924 reads':40s} {st.mean(c):9.4f} +/- {(st.stdev(c) if len(c)>1 else 0):.4f}")
if t: print(f"  {'transcript held constant, 11,924 reads':40s} {st.mean(t):9.4f} +/- {(st.stdev(t) if len(t)>1 else 0):.4f}")
if c and t:
    d=st.mean(t)-st.mean(c)
    pooled=((st.stdev(c) if len(c)>1 else 0)**2 + (st.stdev(t) if len(t)>1 else 0)**2)**0.5
    print(f"\n  cost of holding the transcript constant: {d:+.4f} +/- {pooled:.4f}")
    if abs(d) <= 2*pooled:
        print("  Within noise, so transcript composition contributed nothing detectable.")
    else:
        print("  Outside noise, so some separability did come from transcript composition.")
    print("  Both arms: same read count, same per-barcode balance, all reads at")
    print("  Dorado score 1.0, all primary-aligned. Only the region equalisation differs.")
PY
log "=== done ==="
