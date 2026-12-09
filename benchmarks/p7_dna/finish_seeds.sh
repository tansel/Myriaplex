#!/bin/bash
# Run the remaining seeds concurrently, one per card, then collect.
#
# The driver runs seeds in sequence on the A4000 while the 3090 sits idle, which
# costs about three and a half hours. Accuracy is card independent here: the
# full-retrain ceiling in the freeze-depth ladder computed identically on both
# cards to five decimals. Each record stores the card it ran on.
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"
PY="${PY:-$ROOT/.venv/bin/python}"
MAN="$ROOT/results/manifest_plasmid_rbk96.npz"
TRAIN_FC="FBC27737_rep1,FBC27807_rep1"; VAL_FC="FBC24981_rep2"; TEST_FC="FBC27848_rep2"
NBC=96; MAXR=500000
W=$("$PY" -c "import json;print(json.load(open('results/dna_window_sweep.json'))['best']['window'])")
S=$("$PY" -c "import json;print(json.load(open('results/dna_window_sweep.json'))['best']['skip'])")
echo "[$(date '+%H:%M:%S')] waiting for seed 0, then seeds 1 and 2 in parallel at window $W skip $S"

while ! ls "$ROOT"/results/p2_train_*_dnafull_seed0.json >/dev/null 2>&1; do sleep 120; done
echo "[$(date '+%H:%M:%S')] seed 0 landed"
# the driver exits via its queued TERM once seed 0 finishes; make sure it is gone
sleep 30
D=$(pgrep -f "run_all.sh start" | head -1); [ -n "$D" ] && { kill "$D" 2>/dev/null; sleep 5; }

run_seed(){  # seed, cuda device
  local sd="$1" dev="$2"
  ls "$ROOT"/results/p2_train_*_dnafull_seed${sd}.json >/dev/null 2>&1 && { echo "  seed $sd already done"; return; }
  CUDA_VISIBLE_DEVICES="$dev" "$PY" benchmarks/p2_encoder/train_encoder.py \
    --manifest "$MAN" --seed "$sd" --window "$W" --skip "$S" --protocol named_runs \
    --runs-train "$TRAIN_FC" --runs-val "$VAL_FC" --runs-test "$TEST_FC" \
    --max-train-reads "$MAXR" --n-barcodes "$NBC" --tag "dnafull_seed${sd}" \
    > "$ROOT/logs/dna_full_seed${sd}.log" 2>&1 \
    && echo "  seed $sd done" || echo "  seed $sd FAILED"
}
run_seed 1 1 &   # A4000
run_seed 2 0 &   # 3090
wait

"$PY" - <<'EOF'
import json, glob, statistics as st
rs = []
for f in sorted(glob.glob("results/p2_train_*_dnafull_seed*.json")):
    d = json.load(open(f)); r = d.get("result", {})
    rs.append({"seed": d.get("seed"), "accuracy": r.get("test_retrieval_accuracy"),
               "eer": (r.get("test_verification") or {}).get("eer"),
               "n_classes": r.get("n_classes"),
               "gpu": d.get("hardware", {}).get("gpu_name"), "record": f})
acc = [x["accuracy"] for x in rs if x["accuracy"] is not None]
sweep = json.load(open("results/dna_window_sweep.json"))
try: leak = json.load(open("results/dna_content_leakage_control.json"))
except Exception: leak = None
out = {"experiment": "dna_barcode_retrieval",
       "dataset": "ont-open-data plasmid_2025.04, SQK-RBK114-96",
       "chemistry": "DNA_R10.4.1",
       "split": "named runs: train on both replicate-1 flow cells, validate on "
                "FBC24981_rep2, report on FBC27848_rep2",
       "window": (sweep.get("best") or {}).get("window"),
       "skip": (sweep.get("best") or {}).get("skip"),
       "n_classes": rs[0]["n_classes"] if rs else None,
       "chance": sweep.get("chance"),
       "agreement_mean": round(st.mean(acc), 5) if acc else None,
       "agreement_sd": round(st.stdev(acc), 5) if len(acc) > 1 else None,
       "per_seed": rs, "content_leakage_control": leak,
       "note": ("Labels are Dorado's own barcode assignment, so this is "
                "agreement rather than accuracy. The encoder was trained from "
                "scratch on DNA: this is the retraining case, not enrolment.")}
json.dump(out, open("results/dna_barcode_result.json", "w"), indent=2, default=str)
print("RESULT", json.dumps({k: out[k] for k in
      ("window","skip","n_classes","chance","agreement_mean","agreement_sd")}))
EOF
echo "DNA_RUN_COMPLETE"
