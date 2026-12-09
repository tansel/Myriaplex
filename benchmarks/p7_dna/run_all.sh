#!/bin/bash
# The whole DNA barcode test, start to finish, resumable and interruptable.
#
#   run_all.sh start|status|stop|kill
#
# Stages skip themselves when their output already exists, so an interrupted run
# picks up where it stopped rather than starting again. Written to be left alone:
# campus drops, and the person who started it will be offline.
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"
PY="${PY:-$ROOT/.venv/bin/python}"
DEST="${PLASMID_DEST:-/media/tansel/FastData/plasmid_2025.04}"
# Train on replicate 1, tune on one replicate-2 flow cell, report on the other.
# Val and test sit on different flow cells from each other and from train, so a
# window chosen on val has not seen the run it is judged on.
TRAIN_FC="${TRAIN_FC:-FBC27737_rep1,FBC27807_rep1}"
VAL_FC="${VAL_FC:-FBC24981_rep2}"
TEST_FC="${TEST_FC:-FBC27848_rep2}"
ALL_FC="FBC27737_rep1 FBC27807_rep1 FBC24981_rep2 FBC27848_rep2"
# About 6.1 M reads across the four flow cells. Training on all of them would
# take days per seed for no benefit at 96 classes, so the training side is
# capped and the cap is recorded.
MAX_TRAIN="${MAX_TRAIN:-500000}"
# The whole point is 96 classes. configs/p2_encoder.yaml defaults n_barcodes to
# 4, and leaving it unset has quietly trained on 4 classes twice here, so it is
# passed explicitly at every stage.
NBC="${NBC:-96}"
# The sweep only has to locate the barcode, so it trains on a fraction of the
# data. The reported number comes from the full run at the winning setting.
SWEEP_MAX="${SWEEP_MAX:-150000}"
MAN="$ROOT/results/manifest_plasmid_rbk96.npz"
CTRL="$HOME/.dna_run"; PIDF="$CTRL/pid"; STOPF="$CTRL/stop"; LOG="$CTRL/run.log"
mkdir -p "$CTRL" "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"   # the A4000; the 3090 is shared

log(){ printf '[%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "$LOG"; }
halt(){ [ -f "$STOPF" ] && { log "stop flag set, exiting cleanly"; exit 0; }; }

case "${1:-start}" in
  stop)   touch "$STOPF"; echo "  stop flag set, will exit after the current stage"; exit 0 ;;
  kill)   [ -f "$PIDF" ] && { p=$(cat "$PIDF"); pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; echo "  signalled $p"; } || echo "  not running"; exit 0 ;;
  status)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "  running, pid $(cat "$PIDF")"; else echo "  not running"; fi
    "$ROOT/benchmarks/p7_dna/fetch_plasmid.sh" status
    [ -f "$MAN" ] && echo "  manifest: built" || echo "  manifest: not built"
    [ -f "$ROOT/results/dna_window_sweep.json" ] && echo "  window sweep: done" || echo "  window sweep: not done"
    ls "$ROOT"/results/p2_train_dnafull_*seed*.json 2>/dev/null | wc -l | sed 's/^/  full training seeds done: /'
    [ -f "$ROOT/results/dna_barcode_result.json" ] && echo "  FINAL RESULT WRITTEN" || true
    tail -3 "$LOG" 2>/dev/null | sed 's/^/  /'
    exit 0 ;;
  start) : ;;
  *) echo "usage: run_all.sh {start|status|stop|kill}"; exit 2 ;;
esac

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "  already running"; exit 1; fi
rm -f "$STOPF"; echo $$ > "$PIDF"
trap 'log "signal received, stopping"; rm -f "$PIDF"; exit 130' TERM INT
trap 'rm -f "$PIDF"' EXIT

log "=== DNA barcode test starting ==="

# Stage 1: data
halt
if ! grep -q FETCH_COMPLETE "$HOME/.plasmid_fetch/fetch.log" 2>/dev/null; then
  log "stage 1: fetching data (resumable)"
  PLASMID_DEST="$DEST" PLASMID_FLOWCELLS="$ALL_FC" \
    "$ROOT/benchmarks/p7_dna/fetch_plasmid.sh" start >> "$LOG" 2>&1
  grep -q FETCH_COMPLETE "$HOME/.plasmid_fetch/fetch.log" || {
    log "fetch did not complete; rerun run_all.sh to resume"; exit 1; }
else
  log "stage 1: data already complete"
fi

# Stage 2: manifest
halt
if [ ! -f "$MAN" ]; then
  log "stage 2: building the manifest"
  "$PY" benchmarks/p7_dna/build_plasmid_manifest.py \
    --data-root "$DEST" --flowcells $ALL_FC \
    --out "$MAN" >> "$LOG" 2>&1 || { log "manifest build FAILED"; exit 1; }
else
  log "stage 2: manifest already built"
fi

# The GPU is needed from here on, but not before, so a driver problem does not
# block a ten-hour download. It was broken on 14 October: the driver autoupdated
# and built a module only for a kernel the box had not booted into.
if ! nvidia-smi >/dev/null 2>&1; then
  log "FATAL: nvidia-smi cannot reach the driver. Data is fetched; training cannot start."
  log "  Fix:  sudo apt install linux-modules-nvidia-580-open-\$(uname -r) && sudo modprobe nvidia"
  log "  then rerun run_all.sh start to resume from here."
  exit 1
fi
log "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')"

# Stage 3: find the window. This is the experiment, not a preliminary.
halt
if [ ! -f "$ROOT/results/dna_window_sweep.json" ]; then
  log "stage 3: window sweep"
  "$PY" benchmarks/p7_dna/sweep_window.py --manifest "$MAN" \
    --train-runs "$TRAIN_FC" --val-run "$VAL_FC" --test-run "$TEST_FC" \
    --max-train-reads "$SWEEP_MAX" --n-barcodes "$NBC" \
    --out results/dna_window_sweep.json >> "$LOG" 2>&1 || { log "sweep FAILED"; exit 1; }
else
  log "stage 3: window sweep already done"
fi
W=$("$PY" -c "import json;d=json.load(open('results/dna_window_sweep.json'));print((d['best'] or {}).get('window',''))")
S=$("$PY" -c "import json;d=json.load(open('results/dna_window_sweep.json'));print((d['best'] or {}).get('skip',''))")
[ -n "$W" ] || { log "no winning arm in the sweep; stopping rather than guessing"; exit 1; }
log "best window $W, skip $S"

# Stage 4: the reported number, three seeds at the winning setting
for seed in 0 1 2; do
  halt
  if ls "$ROOT"/results/p2_train_*_dnafull_seed${seed}.json >/dev/null 2>&1; then
    log "stage 4: seed $seed already done"; continue
  fi
  log "stage 4: full training, seed $seed"
  "$PY" benchmarks/p2_encoder/train_encoder.py --manifest "$MAN" \
    --seed "$seed" --window "$W" --skip "$S" --protocol named_runs \
    --runs-train "$TRAIN_FC" --runs-val "$VAL_FC" --runs-test "$TEST_FC" \
    --max-train-reads "$MAX_TRAIN" --n-barcodes "$NBC" \
    --tag "dnafull_seed${seed}" >> "$ROOT/logs/dna_full_seed${seed}.log" 2>&1 \
    || log "  seed $seed FAILED, see logs/dna_full_seed${seed}.log"
done

# Stage 5: collect
halt
"$PY" - <<'EOF' >> "$LOG" 2>&1
import json, glob, statistics as st
rs = []
for f in sorted(glob.glob("results/p2_train_*_dnafull_seed*.json")):
    d = json.load(open(f)); r = d.get("result", {})
    rs.append({"seed": d.get("seed"), "accuracy": r.get("test_retrieval_accuracy"),
               "eer": (r.get("test_verification") or {}).get("eer"),
               "n_classes": r.get("n_classes"), "record": f})
acc = [x["accuracy"] for x in rs if x["accuracy"] is not None]
sweep = json.load(open("results/dna_window_sweep.json"))
leak = None
try:
    leak = json.load(open("results/dna_content_leakage_control.json"))
except Exception:
    pass
out = {"experiment": "dna_barcode_retrieval",
       "dataset": "ont-open-data plasmid_2025.04, SQK-RBK114-96",
       "chemistry": "DNA_R10.4.1", "split": "cross-run, different flow cells",
       "window": (sweep.get("best") or {}).get("window"),
       "skip": (sweep.get("best") or {}).get("skip"),
       "n_classes": rs[0]["n_classes"] if rs else None,
       "chance": sweep.get("chance"),
       "accuracy_mean": round(st.mean(acc), 5) if acc else None,
       "accuracy_sd": round(st.stdev(acc), 5) if len(acc) > 1 else None,
       "per_seed": rs,
       "content_leakage_control": leak,
       "note": ("Labels are Dorado's own barcode assignment, so this is "
                "agreement rather than accuracy. The encoder was trained from "
                "scratch on DNA: this is the retraining case, not enrolment.")}
json.dump(out, open("results/dna_barcode_result.json", "w"), indent=2, default=str)
print("RESULT", json.dumps({k: out[k] for k in
      ("window","skip","n_classes","chance","accuracy_mean","accuracy_sd")}))
EOF
log "DNA_RUN_COMPLETE, see results/dna_barcode_result.json"
