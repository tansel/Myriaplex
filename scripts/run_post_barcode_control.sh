#!/usr/bin/env bash
# The control that failed: train on a window that starts AFTER the barcode.
#
# If the encoder can still separate the classes from signal that contains no
# barcode at all, then the headline accuracies are partly transcript
# recognition and every claim resting on them needs restating. This is the
# other half of the crop test, and the paper says so whichever way it falls.
#
# The first attempt aborted because at skip 10,000 many RNA002 reads are
# shorter than the window. Such a read contributes zero valid frames, the
# attentive pooling softmaxes over nothing and the embedding becomes NaN.
# --min-read-samples drops those reads and records how many.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }

MAN=${MAN:-results/manifest_r1r2_1to24.npz}
GPU=${GPU:-1}
WINDOW=${WINDOW:-8192}
SEEDS=${SEEDS:-0 1 2}
# Where the barcode ends differs by chemistry: about sample 8,000 in RNA002
# and about 3,500 in RNA004, so the skips have to be set per dataset.
SKIPS=${SKIPS:-10000 16000}

# Barcode ends around sample 8,000 in this data, so 10,000 clears it and
# 16,000 is well into the transcript.
for skip in $SKIPS; do
  need=$((skip + WINDOW))
  for seed in $SEEDS; do
    tag="postbc_skip${skip}_seed${seed}"
    if compgen -G "results/p2_train_*_${tag}.json" > /dev/null; then
      log "  $tag already done"
      continue
    fi
    log "--- $tag (needs $need samples per read) ---"
    CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
      benchmarks/p2_encoder/train_encoder.py \
      --manifest "$MAN" --protocol cross_run \
      --window "$WINDOW" --skip "$skip" --min-read-samples "$need" \
      --epochs 8 --seed "$seed" --tag "$tag" 2>&1 | sed "s/^/    /"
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
        t = d["result"].get("test", {}).get("verification", {})
        if "eer" in t:
            out.append((float(t["eer"]), d["result"]["test"]["n_reads"]))
    return out

print(f"  {'window':38s} {'test EER':>18s}  reads")
rows = [("deployed, skip 1000 (barcode included)",
         "results/p2_train_*_resample_dwell_preserved_seed*.json"),
        ("after the barcode, skip 10000", "results/p2_train_*_postbc_skip10000_seed*.json"),
        ("deep in the transcript, skip 16000", "results/p2_train_*_postbc_skip16000_seed*.json")]
for name, pat in rows:
    v = grab(pat)
    if not v:
        print(f"  {name:38s} {'no records':>18s}")
        continue
    e = [x[0] for x in v]
    sd = st.stdev(e) if len(e) > 1 else 0.0
    print(f"  {name:38s} {st.mean(e):9.4f} +/- {sd:.4f}  {v[0][1]:,} ({len(v)} seeds)")
print()
print("  An EER near 0.5 after the barcode means the tail carries nothing and")
print("  the barcode is doing the work. A low EER means the transcript is")
print("  separable on its own and the confound is real.")
PY
log "=== done ==="
