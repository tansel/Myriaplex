#!/usr/bin/env bash
# Match the post-barcode control's arms on the reads they are scored on.
#
# The first pass compared a deployed window scored on 117,898 test reads
# against a post-barcode window scored on 110,372, because the length filter
# only applied to the arms that needed it. That is the same defect this paper
# documents as Error 2: two arms scored on different data. The difference
# looked enormous and may be partly the population.
#
# This runs the deployed window under each length filter the other arms used,
# so every comparison is between arms scored on identical reads.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }

MAN=${MAN:-results/manifest_r1r2_1to24.npz}
GPU=${GPU:-0}
SEEDS=${SEEDS:-0 1 2}

for need in 18192 24192; do
  for seed in $SEEDS; do
    tag="deployed_filt${need}_seed${seed}"
    if compgen -G "results/p2_train_*_${tag}.json" > /dev/null; then
      log "  $tag already done"; continue
    fi
    log "--- $tag (deployed window, same reads as skip $((need - 8192))) ---"
    CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
      benchmarks/p2_encoder/train_encoder.py \
      --manifest "$MAN" --protocol cross_run \
      --window 8192 --skip 1000 --min-read-samples "$need" \
      --epochs 8 --seed "$seed" --tag "$tag" 2>&1 | sed "s/^/    /"
    compgen -G "results/p2_train_*_${tag}.json" > /dev/null \
      || log "  !!! $tag produced no record"
  done
done

log "=== matched comparison ==="
.venv/bin/python - <<'PY'
import glob, json, statistics as st

def grab(pat):
    out = []
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        t = d["result"]["test"]
        if "eer" in t.get("verification", {}):
            out.append((float(t["verification"]["eer"]), int(t["n_reads"])))
    return out

def show(name, pat):
    v = grab(pat)
    if not v:
        print(f"  {name:44s} {'no records':>18s}")
        return
    e = [x[0] for x in v]
    sd = st.stdev(e) if len(e) > 1 else 0.0
    print(f"  {name:44s} {st.mean(e):9.4f} +/- {sd:.4f}  {v[0][1]:>8,} reads  {len(e)} seeds")

print("  Reads long enough for skip 10,000 (>= 18,192 samples)")
show("  deployed window, skip 1000",
     "results/p2_train_*_deployed_filt18192_seed*.json")
show("  after the barcode, skip 10000",
     "results/p2_train_*_postbc_skip10000_seed*.json")
print()
print("  Reads long enough for skip 16,000 (>= 24,192 samples)")
show("  deployed window, skip 1000",
     "results/p2_train_*_deployed_filt24192_seed*.json")
show("  deep in the transcript, skip 16000",
     "results/p2_train_*_postbc_skip16000_seed*.json")
print()
print("  Unmatched reference, scored on every test read:")
show("  deployed window, no length filter",
     "results/p2_train_*_resample_dwell_preserved_seed*.json")
PY
log "=== done ==="
