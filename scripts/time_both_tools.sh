#!/usr/bin/env bash
# Time both demultiplexers on the same card, in one session, with records.
#
# Run this only after the A4000 has been repasted and returned to its 140 W
# default. The reason is not tidiness. The last measurement was taken while the
# card reached 93 C and dropped to 525 MHz out of 2100, and two runs of the same
# benchmark differed by 7%. A throttled card does not throttle both tools
# equally, because they load it differently.
#
# The substantive problem this fixes is not the missing JSON. Our record states
# exactly what its timing covers, "reading pod5, windowing, normalising,
# embedding and index search". SeqTagger's 298,600 reads per minute has no
# timing fields at all, so nobody knows whether its 74.2 s included model
# loading, file reading or only inference. A speed claim needs both sides
# measuring the same thing, and at present the comparison is unsound in an
# unknown direction.
#
# So both tools are timed here two ways: wall time for the whole invocation,
# which is what a user waits for, and the tool's own reported processing time
# where it gives one. Both go in the record and the paper can quote whichever it
# argues for, as long as it says which.
#
# Interleaved rather than blocked, ABABAB, so neither tool gets a consistently
# colder card.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
exec >> logs/time_both_tools.log 2>&1
echo "=================================================================="
echo "=== paired timing started $(date -Is) ==="

REPS="${REPS:-3}"
POD5="${POD5:-data/pod5/GNXM190404}"
KIT="${KIT:-models/b96_RNA002}"
IMAGE="${IMAGE:-lpryszcz/seqtagger@sha256:c8290e5373c2e210fbec03a23915172c28fc03dcbd1ba3266a61c088c5c2bb40}"
OUT="${OUT:-results/paired_timing.json}"
DEV="${DEV:-cuda:1}"

# ---- refuse to measure a card that is not ready --------------------------
idx="${DEV##*:}"
# Split on commas, not whitespace. The name contains spaces ("NVIDIA RTX
# A4000"), so stripping the commas first and letting read split on IFS put the
# wrong token in every variable and made the guard reject the right card for
# the wrong reason.
q=$(nvidia-smi -i "$idx" \
    --query-gpu=name,power.limit,power.default_limit,temperature.gpu \
    --format=csv,noheader,nounits)
IFS=',' read -r name plim ptot temp <<< "$q"
name=$(echo "$name" | xargs); plim=$(echo "$plim" | xargs)
ptot=$(echo "$ptot" | xargs); temp=$(echo "$temp" | xargs)
echo "GPU $idx: $name, limit ${plim} W of ${ptot} W default, ${temp} C idle"

case "$name" in
  *A4000*) ;;
  *) echo "!!! $name is not the A4000. This project reports GPU throughput on"
     echo "    the A4000 only, because that is SeqTagger's published benchmark"
     echo "    hardware and the comparison has to be like for like."; exit 1 ;;
esac
if [ "${plim%.*}" -lt "${ptot%.*}" ]; then
    echo "!!! power limit is ${plim} W against a ${ptot} W default. Restore it with"
    echo "    sudo nvidia-smi -i $idx -pl ${ptot%.*}"
    echo "    Measuring at a reduced limit understates both tools, and understates"
    echo "    ours against SeqTagger's published number specifically."
    exit 1
fi
if [ "${temp%.*}" -gt 55 ]; then
    echo "!!! ${temp} C at idle. A healthy A4000 idles near 40. Repaste first."
    exit 1
fi

[ -d "$POD5" ] || { echo "!!! $POD5 missing"; exit 1; }
n_files=$(find "$POD5" -name '*.pod5' | wc -l)
echo "input: $n_files pod5 files in $POD5"

CK=$(ls -t results/p2_train_*hailoenv_baseline_seed0_checkpoint.pt 2>/dev/null | head -1)
EMB=$(ls -t results/p2_train_*hailoenv_baseline_seed0_embeddings.npz 2>/dev/null | head -1)
[ -n "$CK" ] && [ -n "$EMB" ] || { echo "!!! no strided checkpoint or embeddings"; exit 1; }
echo "ours: $(basename "$CK")"

thermal () {                       # $1 label, samples until killed
    while true; do
        nvidia-smi -i "$idx" --query-gpu=temperature.gpu,clocks.sm,power.draw \
            --format=csv,noheader,nounits
        sleep 2
    done > "/tmp/thermal_$1.csv"
}

echo
for rep in $(seq 1 "$REPS"); do
    echo "--- repetition $rep of $REPS $(date -Is) ---"

    # ---- SeqTagger ------------------------------------------------------
    rm -rf /tmp/st_out; mkdir -p /tmp/st_out
    thermal "st$rep" & TP=$!
    t0=$(date +%s.%N)
    docker run --rm --gpus "device=$idx" \
        -v "$PWD/$POD5:/data:ro" -v /tmp/st_out:/out \
        "$IMAGE" run -i /data -o /out -k "$KIT" > "/tmp/st_log_$rep.txt" 2>&1
    rc=$?
    t1=$(date +%s.%N)
    kill $TP 2>/dev/null
    st_wall=$(echo "$t1 - $t0" | bc)
    echo "  seqtagger rep $rep: rc=$rc, wall ${st_wall}s"

    # ---- ours -----------------------------------------------------------
    thermal "ours$rep" & TP=$!
    t0=$(date +%s.%N)
    .venv/bin/python benchmarks/p4_headtohead/throughput.py \
        --pod5-dir "$POD5" --checkpoint "$CK" --embeddings "$EMB" \
        --manifest results/manifest_r1r2_1to24.npz --device "$DEV" \
        --batch-size 256 --num-workers 8 --max-reads 60000 \
        --out "results/paired_timing_ours_rep${rep}.json" \
        > "/tmp/ours_log_$rep.txt" 2>&1
    t1=$(date +%s.%N)
    kill $TP 2>/dev/null
    ours_wall=$(echo "$t1 - $t0" | bc)
    echo "  ours rep $rep: wall ${ours_wall}s"
done

echo
echo "--- summarising $(date -Is) ---"
.venv/bin/python scripts/summarise_paired_timing.py --reps "$REPS" --out "$OUT" \
    || echo "!!! summary failed"
echo "=== paired timing done $(date -Is) ==="
