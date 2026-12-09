#!/usr/bin/env bash
# Wait until a run is genuinely finished, not merely between its seeds.
#
# The first version of this waited on the training process. A multi-seed run
# exits that process between seeds while it evaluates and writes its record, so
# the wait fell through the gap and two jobs ended up sharing the card. This
# waits on a completion condition instead: the expected number of records exists
# AND nothing is training, both true on several consecutive checks.
#
#   wait_for.sh <glob> <expected_count> [settle_checks] [interval_s]
set -u
glob="$1"; want="$2"; settle="${3:-3}"; interval="${4:-60}"
ok=0
while :; do
  # shellcheck disable=SC2086
  n=$(ls $glob 2>/dev/null | wc -l | tr -d ' ')
  busy=0
  # Bracket notation so pgrep never matches this script's own command line.
  pgrep -f "train_encode[r]" >/dev/null && busy=1
  pgrep -f "run_scalin[g].py" >/dev/null && busy=1
  if [ "${n:-0}" -ge "$want" ] && [ "$busy" -eq 0 ]; then
    ok=$((ok + 1))
    [ "$ok" -ge "$settle" ] && break
  else
    ok=0
  fi
  sleep "$interval"
done
echo "wait_for: $glob reached $want records and the GPU is idle"
