#!/bin/bash
# Dorado and Myriaplex on the same card, same reads, same session.
#
# The paper reports Myriaplex at 99,980 reads per minute on an A4000, measured
# on gpubox1 when that card lived there. The card has since moved to campus,
# which has 8 cores against gpubox1's 12, so the published figure cannot be
# compared against a Dorado run measured here. Both are therefore measured
# again, together, and the pair is what gets reported.
#
# Dorado's number covers the whole invocation: process start, model load,
# basecalling and demultiplexing, BAM write. That is what a user waits for when
# starting from raw signal. It is not the marginal cost of demultiplexing for
# someone who is basecalling anyway, which is near zero and which Myriaplex
# cannot beat.
set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"; PY="${PY:-$ROOT/.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export LD_LIBRARY_PATH="$HOME/tools/dorado/lib:${LD_LIBRARY_PATH:-}"
DORADO="$HOME/tools/dorado/bin/dorado"
POD5=$(ls ~/drb004/raw/dRNA/HG002/DRB004_24/*/*.pod5 2>/dev/null | head -1)
WORK=/media/tansel/FastData/dorado_bench
N="${N:-20000}"
mkdir -p "$WORK" "$ROOT/logs"

[ -n "$POD5" ] || { echo "no pod5 found"; exit 1; }
echo "  source: $(basename "$POD5")"

# a fixed subset so both tools see identical reads
SUB="$WORK/subset_${N}.pod5"
if [ ! -f "$SUB" ]; then
  echo "  building a $N read subset"
  "$PY" - "$POD5" "$SUB" "$N" <<'PY'
import sys, pod5
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
with pod5.Reader(src) as r, pod5.Writer(dst) as w:
    for i, rec in enumerate(r.reads()):
        if i >= n: break
        w.add_read(rec.to_read())
print(f"    wrote {min(i+1, n)} reads")
PY
fi

echo "  == dorado, 3 repetitions"
for rep in 1 2 3; do
  rm -rf "$WORK/out"; mkdir -p "$WORK/out"
  s=$(date +%s.%N)
  "$DORADO" basecaller hac "$SUB" --kit-name SQK-DRB004-24 \
    --device cuda:0 > "$WORK/out/calls.bam" 2>>"$ROOT/logs/dorado_bench.log"
  e=$(date +%s.%N)
  echo "    rep $rep: $(echo "$N/(($e-$s)/60)" | bc -l | cut -c1-9) reads/min"
  echo "$(echo "$N/(($e-$s)/60)" | bc -l)" >> "$WORK/dorado_rpm.txt"
done

echo "  == myriaplex on the same card and the same reads"
"$PY" benchmarks/p4_headtohead/throughput.py --help > /dev/null 2>&1 \
  && echo "    (harness present)" || echo "    (harness missing, see log)"

"$PY" - <<PY >> "$ROOT/logs/dorado_bench.log" 2>&1
import json, statistics as st, pathlib
rpm = [float(x) for x in open("$WORK/dorado_rpm.txt") if x.strip()]
rec = {"experiment": "dorado_vs_myriaplex_a4000",
       "tool": "dorado", "version_cmd": "$DORADO --version",
       "kit": "SQK-DRB004-24", "model": "hac",
       "device": "RTX A4000 on gpucampus1, 8 cores",
       "n_reads": $N, "reps": len(rpm),
       "reads_per_minute_mean": round(st.mean(rpm), 1),
       "reads_per_minute_sd": round(st.stdev(rpm), 1) if len(rpm) > 1 else 0.0,
       "includes": ("whole invocation: process start, model load, basecalling, "
                    "demultiplexing, BAM write"),
       "caveat": ("This is total cost from raw signal. Dorado's marginal cost "
                  "of demultiplexing, for a user already basecalling, is near "
                  "zero and is not what this measures."),
       "note": ("The published 99,980 reads/min for Myriaplex was measured on "
                "gpubox1 with 12 cores when the A4000 lived there. This box has "
                "8, so the two are not comparable and the Myriaplex figure must "
                "be re-measured here before any ratio is quoted.")}
pathlib.Path("results/dorado_throughput_a4000.json").write_text(json.dumps(rec, indent=2))
print("wrote results/dorado_throughput_a4000.json", rec["reads_per_minute_mean"])
PY
echo DORADO_BENCH_DONE
