#!/usr/bin/env bash
# SeqTagger against us on the A4000, matched on the reads each one processes.
#
# The earlier paired timing gave SeqTagger the whole 369,416 read directory and
# capped us at 60,000. Both tools then had their fixed costs, container start
# and model load for SeqTagger, process start and index load for us, amortised
# over very different workloads, and the ratio quoted in the paper inherited
# that. It favoured SeqTagger by an unknown amount.
#
# Here both tools run the same directory, so every fixed cost is spread over
# the same 369,416 reads. Wall clock is the basis, since it is the only one
# both tools report on the same terms, and each tool's own timer is recorded
# next to it so the difference between the two bases stays visible.
#
# A4000 only. The project forbids reporting throughput from the 3090 Ti.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "[$(date -Is)] $*"; }

POD5=${POD5:-data/pod5/GNXM190404}
CK=${CK:-results/p2_train_20260812T163106Z_h2h_strided_seed1_checkpoint.pt}
EMB=${EMB:-results/p2_train_20260812T163106Z_h2h_strided_seed1_embeddings.npz}
IMAGE=${IMAGE:-lpryszcz/seqtagger@sha256:c8290e5373c2e210fbec03a23915172c28fc03dcbd1ba3266a61c088c5c2bb40}
KIT=${KIT:-models/b96_RNA002}   # the image wants the path, not the bare name
REPS=${REPS:-3}
OUT=results/paired_timing_matched.json

idx=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F, '/A4000/{gsub(/ /,"",$1); print $1; exit}')
if [ -z "$idx" ]; then log "!!! no A4000 on this host, refusing to time on another card"; exit 1; fi
log "using GPU $idx ($(nvidia-smi -i "$idx" --query-gpu=name --format=csv,noheader))"

N=$(.venv/bin/python -c "
import pod5, glob
print(sum(pod5.Reader(f).num_reads for f in glob.glob('$POD5/*.pod5')))
")
log "matched workload: $N reads for both tools"

st_walls=(); our_walls=(); st_own=(); our_own=()
for rep in $(seq 1 "$REPS"); do
  log "--- repetition $rep ---"

  rm -rf /tmp/stm_out; mkdir -p /tmp/stm_out
  t0=$(date +%s.%N)
  docker run --rm --gpus "device=$idx" \
      -v "$PWD/$POD5:/data:ro" -v /tmp/stm_out:/out \
      "$IMAGE" run -i /data -o /out -k "$KIT" > "/tmp/stm_log_$rep.txt" 2>&1
  t1=$(date +%s.%N)
  w=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')
  st_walls+=("$w")
  own=$(grep -oE "Time elapsed: [0-9:.]+" "/tmp/stm_log_$rep.txt" | tail -1 | sed 's/Time elapsed: //')
  st_own+=("$own")
  log "  seqtagger wall ${w}s -> $(awk -v n="$N" -v s="$w" 'BEGIN{printf "%.0f", n*60/s}') reads/min   own timer ${own:-none}"

  t0=$(date +%s.%N)
  CUDA_VISIBLE_DEVICES="$idx" .venv/bin/python benchmarks/p4_headtohead/throughput.py \
      --pod5-dir "$POD5" --checkpoint "$CK" --embeddings "$EMB" \
      --manifest results/manifest_r1r2_1to24.npz --device cuda:0 \
      --batch-size 256 --num-workers 8 --max-reads "$N" \
      --out "results/paired_matched_ours_rep${rep}.json" \
      > "/tmp/ourm_log_$rep.txt" 2>&1
  t1=$(date +%s.%N)
  w=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')
  our_walls+=("$w")
  o=$(grep -oE "[0-9.]+ reads/minute" "/tmp/ourm_log_$rep.txt" | tail -1)
  our_own+=("$o")
  log "  ours      wall ${w}s -> $(awk -v n="$N" -v s="$w" 'BEGIN{printf "%.0f", n*60/s}') reads/min   own timer ${o:-none}"
done

log "=== matched summary ==="
.venv/bin/python - "$N" "${st_walls[*]}" "${our_walls[*]}" <<'PY' | tee -a /dev/stderr
import json, statistics as st, sys, subprocess, datetime
n = int(sys.argv[1])
sw = [float(x) for x in sys.argv[2].split()]
ow = [float(x) for x in sys.argv[3].split()]
srate = [n*60/x for x in sw]
orate = [n*60/x for x in ow]
def f(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)
sm, ss = f(srate); om, os_ = f(orate)
print(f"  reads per tool per repetition: {n:,}")
print(f"  seqtagger  {sm:10,.0f} +/- {ss:,.0f} reads/min (wall)")
print(f"  ours       {om:10,.0f} +/- {os_:,.0f} reads/min (wall)")
print(f"  SeqTagger is {sm/om:.2f} times faster on matched reads.")
try:
    commit = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
except Exception:
    commit = "not a git repo"
rec = {"experiment": "paired_timing_matched", "commit": commit,
       "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
       "gpu": "NVIDIA RTX A4000", "reads_each": n,
       "seqtagger_wall_s": sw, "ours_wall_s": ow,
       "seqtagger_reads_per_minute": srate, "ours_reads_per_minute": orate,
       "seqtagger_speedup_over_ours": sm/om,
       "note": ("Both tools processed the same read directory, so container "
                "start and model load for SeqTagger and process start and "
                "index load for ours are amortised over identical workloads. "
                "The earlier paired_timing gave SeqTagger 369,416 reads and "
                "capped ours at 60,000, which favoured SeqTagger by an "
                "unmeasured amount. Wall clock is the shared basis.")}
json.dump(rec, open("results/paired_timing_matched.json","w"), indent=2)
print("  wrote results/paired_timing_matched.json")
PY
log "=== done ==="
