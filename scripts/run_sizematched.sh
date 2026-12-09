#!/usr/bin/env bash
# The control the transcript-matched comparison needs.
#
# The transcript-matched arm has 64,844 reads against the unmatched arm's
# 303,260, so any difference between them confounds the control with training
# set size. This arm is unmatched on transcript but identical in size, so the
# three together separate the two effects.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }
GPU=${GPU:-1}

for seed in 0 1 2; do
  tag="sizematched_seed${seed}"
  if compgen -G "results/p2_train_*_${tag}.json" > /dev/null; then log "  $tag done"; continue; fi
  log "--- $tag ---"
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
    benchmarks/p2_encoder/train_encoder.py \
    --manifest results/manifest_drb004_sizematched.npz --protocol cross_run \
    --window 8192 --skip 1000 --epochs 8 --seed "$seed" --tag "$tag" 2>&1 | sed "s/^/    /"
done

log "=== three arms, only the last pair is a fair comparison ==="
.venv/bin/python - <<'PY'
import glob, json, statistics as st
def grab(p):
    e=[]
    for f in sorted(glob.glob(p)):
        v=json.load(open(f))["result"]["test"]["verification"]
        if "eer" in v: e.append(float(v["eer"]))
    return e
rows=[("results/p2_train_*_hiconf_seed*.json","unmatched, 303,260 reads","different size"),
      ("results/p2_train_*_sizematched_seed*.json","unmatched, 64,844 reads","the control"),
      ("results/p2_train_*_tmatched_seed*.json","transcript held constant, 64,844","the test")]
print(f"  {'arm':38s} {'test EER':>18s}   role")
got={}
for pat,name,role in rows:
    e=grab(pat)
    if not e: print(f"  {name:38s} {'no records':>18s}   {role}"); continue
    got[role]=st.mean(e)
    print(f"  {name:38s} {st.mean(e):9.4f} +/- {(st.stdev(e) if len(e)>1 else 0):.4f}   {role}")
if "the control" in got and "the test" in got:
    d=got["the test"]-got["the control"]
    print(f"\n  cost of holding the transcript constant, at equal size: {d:+.4f}")
    if abs(d) < 0.002:
        print("  Indistinguishable, so transcript composition was contributing nothing.")
    elif d > 0:
        print("  The matched arm is worse, so some separability did come from transcript.")
    else:
        print("  The matched arm is better, which would need explaining.")
PY
log "=== done ==="
