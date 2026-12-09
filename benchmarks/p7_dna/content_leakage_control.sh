#!/bin/bash
# Is the encoder reading the DNA barcode, or the plasmid behind it?
#
# The window sweep found the same pattern S7 documents for RNA: validation EER
# improves monotonically with window size, 0.3191 at 1024 samples down to 0.0024
# at 8192. R10.4.1 runs at 12.5 samples per base and the barcode is 24 nt, so
# roughly 300 samples carry it and the discriminative region should be done by
# about 2,500. Something past that is carrying information.
#
# It matters more here than it did for RNA. These are 96 barcodes on plasmid
# libraries, and a plasmid insert is a long, highly distinctive sequence. If
# each barcode carries a different construct, an encoder can identify the
# construct and never read the barcode at all, and every figure from the 8192
# window would be measuring the wrong thing.
#
# The control trains on windows that begin well after the barcode has ended.
#
#   post_bc  skip 12000, window 8192. Starts about 9,500 samples past the end
#            of the discriminative region, so deep in the insert.
#   far_bc   skip 24000, window 8192. Further still.
#
# A high EER on both is the reassuring outcome. Anything near the 0.0024 the
# normal window reaches means the plasmid, not the barcode, is being read.
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"
PY="${PY:-$ROOT/.venv/bin/python}"
MAN="$ROOT/results/manifest_plasmid_rbk96.npz"
TRAIN_FC="${TRAIN_FC:-FBC27737_rep1,FBC27807_rep1}"
VAL_FC="${VAL_FC:-FBC24981_rep2}"
TEST_FC="${TEST_FC:-FBC27848_rep2}"
NBC="${NBC:-96}"
MAXR="${MAXR:-150000}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"   # 3090, idle
mkdir -p "$ROOT/logs"

for spec in "post_bc:12000" "far_bc:24000"; do
  name="${spec%%:*}"; skip="${spec##*:}"
  tag="dnaleak_${name}_seed0"
  if ls "$ROOT"/results/p2_train_*_"$tag".json >/dev/null 2>&1; then
    echo "  skip $tag, already done"; continue
  fi
  echo "  == $name: skip $skip, window 8192, $NBC barcodes"
  "$PY" benchmarks/p2_encoder/train_encoder.py --manifest "$MAN" \
    --seed 0 --epochs 4 --window 8192 --skip "$skip" --protocol named_runs \
    --runs-train "$TRAIN_FC" --runs-val "$VAL_FC" --runs-test "$TEST_FC" \
    --max-train-reads "$MAXR" --n-barcodes "$NBC" --min-read-samples $((skip+8192)) \
    --tag "$tag" > "$ROOT/logs/${tag}.log" 2>&1 \
    || { echo "    FAILED, see logs/${tag}.log"; continue; }
  echo "    done"
done

"$PY" - <<'EOF'
import json, glob
rows = []
for name in ("post_bc", "far_bc"):
    hits = sorted(glob.glob(f"results/p2_train_*_dnaleak_{name}_seed0.json"))
    if not hits:
        rows.append({"arm": name, "missing": True}); continue
    d = json.load(open(hits[-1])); r = d["result"]; c = d["config"]["train"]
    v = (r.get("val") or {}).get("verification", {})
    rows.append({"arm": name, "skip": c["skip"], "window": c["window"],
                 "n_classes": r.get("n_classes"),
                 "val_eer": v.get("eer"),
                 "n_train": d["split"]["sizes"]["train"],
                 "record": hits[-1]})
out = {"experiment": "dna_content_leakage_control",
       "question": ("Does the encoder separate 96 DNA barcodes using the "
                    "barcode, or the plasmid insert behind it? Trains on "
                    "windows starting long after the barcode has ended."),
       "normal_window_val_eer": 0.00236,
       "normal_window": {"window": 8192, "skip": 500},
       "arms": rows,
       "reading": ("A high EER on both arms means the barcode is doing the "
                   "work. An EER near 0.0024 means the insert is, and no "
                   "figure from the normal window can be attributed to the "
                   "barcode.")}
json.dump(out, open("results/dna_content_leakage_control.json", "w"), indent=2)
print(json.dumps(out["arms"], indent=2))
EOF
echo LEAKAGE_CONTROL_DONE
