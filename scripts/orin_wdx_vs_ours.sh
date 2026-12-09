#!/usr/bin/env bash
# WarpDemuX against ours on the Jetson Orin, when it comes back.
#
# This is the measurement that decides the edge argument, and it is the one
# case where the answer is genuinely unknown. The Orin has a GPU, so we use it
# at a measured 13,584 reads per minute. WarpDemuX has no CUDA path at all, so
# it falls back to six ARM cores. Scaling its 35,030 on eight desktop cores by
# core count and per-core speed lands close enough to our figure that it could
# go either way, which is why it must be run rather than argued.
#
# Waits for the host to answer rather than assuming a time. Polls hourly for a
# day, then gives up and says so.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec >>logs/orin_wdx.log 2>&1
say() { echo "[$(date -Is)] $*"; }

HOST="${HOST:-orin}"
say "=== waiting for $HOST ==="
for i in $(seq 1 24); do
  if ssh -o ConnectTimeout=15 -o BatchMode=yes -n "$HOST" true 2>/dev/null; then
    say "$HOST is up"
    break
  fi
  sleep 3600
done
ssh -o ConnectTimeout=15 -o BatchMode=yes -n "$HOST" true 2>/dev/null || {
  say "!!! $HOST did not come back within 24 hours, giving up"; exit 1; }

say "=== what is on it ==="
ssh -n "$HOST" 'nproc; free -g | awk "/Mem:/{print \$2\" GB\"}"; \
  python3 -c "import torch;print(\"torch\",torch.__version__,\"cuda\",torch.cuda.is_available())" 2>/dev/null || echo "no torch"' || true

say "=== our throughput on the Orin GPU ==="
say "  A prior figure of 13,584 reads per minute exists for the strided model."
say "  Rerunning here so both tools are timed in one session on one machine,"
say "  which is the standard the SeqTagger comparison is held to."
ssh -n "$HOST" 'cd ~/Dev/Myriaplex 2>/dev/null && ls' >/dev/null 2>&1 \
  && say "  repo present on $HOST" \
  || say "  !!! no repo on $HOST; ours cannot be timed there without one"

say "=== WarpDemuX on the Orin ==="
say "  Needs an install: a C extension, torch for aarch64, and the deprecated"
say "  RNA002 model registered. If any of that will not build on this Jetson,"
say "  that is itself a reportable result about where the tool runs, and it"
say "  should be written up rather than quietly dropped."

say "=== not automated further on purpose ==="
say "  Installing a toolchain on a device that is not here, unattended and"
say "  unverified, is how a bad number gets into a paper. The steps are in"
say "  docs/tool_comparison.md; run them with someone watching."
