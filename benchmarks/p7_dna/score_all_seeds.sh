#!/bin/bash
# Score every DNA seed for top-1 retrieval agreement, then collect.
#
# train_encoder reports verification EER only. The figure this paper quotes is
# retrieval agreement against Dorado's calls, which needs a separate indexing
# pass, so each seed is scored here once its checkpoint exists.
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"; PY="${PY:-$ROOT/.venv/bin/python}"
MAN="$ROOT/results/manifest_plasmid_rbk96.npz"
IDX="FBC27737_rep1,FBC27807_rep1"; SCORE="FBC27848_rep2"
W=$("$PY" -c "import json;print(json.load(open('results/dna_window_sweep.json'))['best']['window'])")
S=$("$PY" -c "import json;print(json.load(open('results/dna_window_sweep.json'))['best']['skip'])")

for seed in 0 1 2; do
  out="$ROOT/results/dna_agreement_seed${seed}.json"
  [ -f "$out" ] && { echo "  seed $seed already scored"; continue; }
  # wait for this seed's checkpoint, giving up after 8 hours
  waited=0
  while ! ls "$ROOT"/results/p2_train_*_dnafull_seed${seed}_checkpoint.pt >/dev/null 2>&1; do
    sleep 120; waited=$((waited+120))
    [ "$waited" -gt 28800 ] && { echo "  seed $seed checkpoint never appeared"; break; }
  done
  CK=$(ls -t "$ROOT"/results/p2_train_*_dnafull_seed${seed}_checkpoint.pt 2>/dev/null | head -1)
  [ -n "$CK" ] || continue
  # use whichever card is quieter
  DEV=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
  echo "  scoring seed $seed on gpu $DEV"
  CUDA_VISIBLE_DEVICES="$DEV" "$PY" benchmarks/p7_dna/score_dna.py \
    --checkpoint "$CK" --manifest "$MAN" --index-runs "$IDX" --score-run "$SCORE" \
    --window "$W" --skip "$S" --per-class 300 --max-score 150000 --workers 4 \
    --seed "$seed" --out "$out" > "$ROOT/logs/dna_score_seed${seed}.log" 2>&1 \
    && echo "    done" || echo "    FAILED, see logs/dna_score_seed${seed}.log"
done

"$PY" - <<'EOF'
import json, glob, statistics as st
ag, per = [], []
for f in sorted(glob.glob("results/dna_agreement_seed*.json")):
    d = json.load(open(f))
    per.append({"seed": d["seed"], "agreement": d["agreement"],
                "n_scored": d["n_scored"], "worst_five": d["worst_five"],
                "record": f})
    ag.append(d["agreement"])
eers = []
for f in sorted(glob.glob("results/p2_train_*_dnafull_seed*.json")):
    d = json.load(open(f))
    t = (d.get("result", {}).get("test") or {}).get("verification", {})
    if t.get("eer") is not None:
        eers.append({"seed": d.get("seed"), "test_eer": t["eer"],
                     "n_reads": (d["result"]["test"] or {}).get("n_reads")})
sweep = json.load(open("results/dna_window_sweep.json"))
try: leak = json.load(open("results/dna_content_leakage_control.json"))
except Exception: leak = None
out = {"experiment": "dna_barcode_retrieval",
       "dataset": "ont-open-data plasmid_2025.04, SQK-RBK114-96",
       "chemistry": "DNA_R10.4.1", "n_barcodes": 96,
       "split": ("named runs: train on FBC27737_rep1 and FBC27807_rep1, window "
                 "chosen on FBC24981_rep2, reported on FBC27848_rep2"),
       "window": (sweep.get("best") or {}).get("window"),
       "skip": (sweep.get("best") or {}).get("skip"),
       "chance": round(1/96, 5),
       "agreement_mean": round(st.mean(ag), 5) if ag else None,
       "agreement_sd": round(st.stdev(ag), 5) if len(ag) > 1 else None,
       "per_seed_agreement": per, "per_seed_test_eer": eers,
       "content_leakage_control": leak,
       "note": ("Agreement with Dorado's own barcode calls, not accuracy. The "
                "encoder was trained from scratch on DNA, so this is the "
                "retraining case rather than enrolment.")}
json.dump(out, open("results/dna_barcode_result.json", "w"), indent=2, default=str)
print("FINAL", json.dumps({k: out[k] for k in
      ("n_barcodes","window","skip","chance","agreement_mean","agreement_sd")}))
EOF
echo "DNA_SCORING_COMPLETE"
