#!/usr/bin/env bash
# WarpDemuX against us on a Raspberry Pi 4B, with the earlier defects removed.
#
# Two things were wrong with the first attempt.
#
#   1. `bc` is not installed on this Pi, so every wall-clock line came out
#      empty and the summary fell back on whatever each tool said about itself.
#      Arithmetic is done in awk here, which is present.
#
#   2. WarpDemuX ran the whole 8,000 read payload while we ran 400, so our
#      rate carried the model load amortised over twenty times fewer reads.
#      That penalises us for nothing. Rather than guess how large the effect
#      is, we run ours at 400 and at 2,000 and report both: if the rate climbs
#      with the larger set, the earlier figure was startup limited and should
#      not be quoted.
#
# Both timing bases are given, each tool's own figure and the wall clock, since
# a ratio that does not say what it covers is exactly the criticism made of the
# earlier SeqTagger comparison.
set -u
cd "$HOME/mx" || exit 1
LOG=${LOG:-pi_compare_strided.log}
say() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
: > "$LOG"

POD5=${POD5:-$HOME/mx/payload}
V=${V:-$HOME/wdx_venv/bin/python}
REPS=${REPS:-2}
# The deployed model is the strided one: it is what the head-to-head and the
# energy record use. An earlier run of this script used r1r2_checkpoint.pt, the
# unstrided model, and measured 48 reads/min against the strided model's 144.
CKPT=${CKPT:-payload/strided_checkpoint.pt}

elapsed() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.1f", b-a}'; }
rate()    { awk -v n="$1" -v s="$2" 'BEGIN{ if (s+0>0) printf "%.0f", n*60/s; else print "na" }'; }

say "=== board ==="
say "  $(nproc) cores, $(free -m | awk '/Mem:/{print $2}') MB, $(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
say "  throttled at start: $(vcgencmd get_throttled 2>/dev/null || echo unavailable)"

for rep in $(seq 1 "$REPS"); do
  say "--- repetition $rep ---"

  rm -rf /tmp/wdx_pi_out_$rep; mkdir -p /tmp/wdx_pi_out_$rep
  t0=$(date +%s.%N)
  $V -c "
from warpdemux.main import main; import sys
sys.argv=['warpdemux','demux','-i','$POD5','-o','/tmp/wdx_pi_out_$rep',
          '-m','WDX12_rna002_v0_4_4','-j','4']
try: main()
except SystemExit: pass
" > /tmp/wdx_pi_$rep.log 2>&1
  t1=$(date +%s.%N)
  w=$(elapsed "$t0" "$t1")
  det=$(grep -oE "Adapter was successfully detected in [0-9]+ / [0-9]+" /tmp/wdx_pi_$rep.log | tail -1)
  n_wdx=$(echo "$det" | grep -oE "/ [0-9]+" | grep -oE "[0-9]+")
  n_wdx=${n_wdx:-8000}
  say "  warpdemux  $n_wdx reads, wall ${w}s -> $(rate "$n_wdx" "$w") reads/min"
  [ -n "$det" ] && say "    $det"

  for n in 400 2000; do
    t0=$(date +%s.%N)
    .venv/bin/python payload/scripts/edge_benchmark.py \
      --signal-dir "$POD5" --checkpoint "$CKPT" \
      --device cpu --batch-size 8 --num-workers 3 --max-reads "$n" \
      --out results/pi_ours_rep${rep}_n${n}.json > /tmp/ours_pi_${rep}_${n}.log 2>&1
    t1=$(date +%s.%N)
    o=$(elapsed "$t0" "$t1")
    own=$(grep -oE "[0-9.]+ reads/minute" /tmp/ours_pi_${rep}_${n}.log | tail -1)
    say "  ours       $n reads, wall ${o}s -> $(rate "$n" "$o") reads/min   own timer: ${own:-none}"
  done

  say "  throttled after: $(vcgencmd get_throttled 2>/dev/null || echo unavailable)"
done

say "=== summary (wall clock, which is the only basis both tools share) ==="
awk '
  /warpdemux .* reads, wall/ { for(i=1;i<=NF;i++) if($i=="reads/min"){ w[++wc]=$(i-1) } }
  /ours       400 reads, wall/  { for(i=1;i<=NF;i++) if($i=="reads/min"){ a[++ac]=$(i-1) } }
  /ours       2000 reads, wall/ { for(i=1;i<=NF;i++) if($i=="reads/min"){ b[++bc]=$(i-1) } }
  END{
    ws=0; for(i=1;i<=wc;i++) ws+=w[i];
    as=0; for(i=1;i<=ac;i++) as+=a[i];
    bs=0; for(i=1;i<=bc;i++) bs+=b[i];
    if(!wc || !bc){ print "  not enough repetitions completed"; exit }
    wm=ws/wc; am=(ac?as/ac:0); bm=bs/bc;
    printf "  ours, 400 reads    %8.0f reads/min (%d reps)\n", am, ac;
    printf "  ours, 2000 reads   %8.0f reads/min (%d reps)\n", bm, bc;
    printf "  warpdemux          %8.0f reads/min (%d reps)\n", wm, wc;
    printf "\n  WarpDemuX is %.1f times faster than us at our better size.\n", wm/bm;
    if (am>0) printf "  Our rate changed %+.0f%% from 400 to 2000 reads, so startup %s.\n",
                     100*(bm-am)/am, (bm>am*1.15 ? "was distorting the smaller run" : "is not the main cost");
  }' "$LOG" | tee -a "$LOG"
say "=== done ==="
