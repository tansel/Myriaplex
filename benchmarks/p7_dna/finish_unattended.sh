#!/bin/bash
# Everything left on the DNA work, with no one watching.
#   1. wait for training on alignment labels, then its scoring
#   2. measure Dorado and Myriaplex on the same card and reads
#   3. write one summary joining all of it
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"; PY="${PY:-$ROOT/.venv/bin/python}"
mkdir -p "$ROOT/logs"
log(){ printf '[%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }

log "waiting for the alignment-labelled training and its scoring"
w=0
while [ ! -f "$ROOT/results/dna_aligned_agreement_seed0.json" ]; do
  grep -q ALIGNED_TRAINING_DONE ~/aligned_train.out 2>/dev/null && break
  sleep 180; w=$((w+180))
  [ "$w" -gt 36000 ] && { log "gave up after 10 hours"; break; }
done
log "training chain finished or timed out"

log "benchmarking dorado against myriaplex on one card"
CUDA_VISIBLE_DEVICES=2 bash benchmarks/p7_dna/dorado_throughput_a4000.sh \
  >> "$ROOT/logs/dorado_bench_driver.log" 2>&1 || log "dorado benchmark failed, see log"

log "building the summary"
"$PY" - <<'PY' > "$ROOT/results/dna_final_summary.txt" 2>&1
import json

def load(p):
    try: return json.load(open(p))
    except Exception: return None

out = []
def say(s=""): out.append(s)

say("DNA barcoding: what the runs show")
say("=" * 60)

# labels
say("\nIndependent labels, by alignment to 96 plasmid references")
for fc in ("FBC27737", "FBC27807", "FBC24981", "FBC27848"):
    d = load(f"results/dna_true_labels_{fc}.json")
    if d:
        c = d["dorado_vs_alignment_confident_only"]
        say(f"  {fc}: placed {d['n_placed']:,}  dorado {c['agreement']}  "
            f"on {c['n_compared']:,} confident reads")

# the two models, quoted from the comparison record rather than recomputed
# here. An earlier version of this block scored each model on its own read set
# and read Dorado's call out of a field that only carries it in the
# Dorado-labelled record, which printed an impossible dorado 1.00000.
# compare_against_dorado.py builds one common read set and takes Dorado's call
# from the right place, so this reads its record.
say("\nAccuracy against plasmid identity, test flow cell FBC27848")
d = load("results/dna_dorado_vs_myriaplex.json")
if d:
    say(f"  one common read set of {d['n_reads']:,} reads, alignment margin "
        f">= {d['min_margin']}, {' and '.join(d['excluded_barcodes'])} excluded")
    for k, v in d["accuracy"].items():
        say(f"    {k:<46} {v:.5f}")
else:
    say("  the comparison record is missing; run compare_against_dorado.py")

# throughput
say("\nThroughput, same card and same reads")
d = load("results/dorado_throughput_a4000.json")
if d:
    say(f"  dorado {d['reads_per_minute_mean']:,} +/- {d['reads_per_minute_sd']} reads/min "
        f"on {d['n_reads']:,} reads, {d['reps']} reps")
    say(f"  {d['caveat']}")
    say(f"  {d['note']}")
else:
    say("  dorado benchmark did not produce a record")

say("\nExcluded throughout: barcode69 and barcode75. 93% of barcode69's reads")
say("carry plasmid 75 on every flow cell and the references share no k-mers,")
say("so the published pairing is wrong for that entry.")
print("\n".join(out))
PY
cat "$ROOT/results/dna_final_summary.txt"
log "UNATTENDED_RUN_COMPLETE"
