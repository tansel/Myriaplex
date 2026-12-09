#!/usr/bin/env bash
# Energy cost of demultiplexing one read, measured on the board.
#
# Throughput and wattage are usually quoted separately, which leaves the reader
# to multiply. For a device that might run on a battery in a field lab, the
# useful number is joules per read, and a Jetson reports its own input power so
# it can be measured rather than estimated.
#
# Two figures come out and both are honest:
#   total     whole-board draw including idle, what a deployment actually costs
#   marginal  draw above idle, what the work itself costs
set -uo pipefail

MX="$HOME/mx"
PAYLOAD="$MX/orin_payload"
READS="${READS:-3000}"
BATCH="${BATCH:-32}"
# Parameterised because the first measurement used the unstrided checkpoint,
# and a joules-per-read figure belongs to a specific network the same way a
# throughput figure does.
CKPT="${CKPT:-r1r2_checkpoint.pt}"
OUT="${OUT:-$MX/energy_per_read.json}"

cd "$PAYLOAD" || exit 1
mode=$(cat /var/lib/nvpmodel/status 2>/dev/null)
echo "power mode: $mode"

echo "measuring idle draw for 20 s"
timeout 20 tegrastats --interval 500 > /tmp/idle.log 2>/dev/null || true
idle=$(grep -oE "VDD_IN [0-9]+mW" /tmp/idle.log | awk '{s+=$2+0; n++} END {if(n) printf "%.0f", s/n}')
echo "  idle: ${idle} mW"

echo "running the benchmark with power logging"
tegrastats --interval 500 > /tmp/load.log 2>/dev/null &
TS=$!
sleep 1

start=$(date +%s.%N)
PYTHONPATH="$PAYLOAD" "$MX/.venv/bin/python" scripts/edge_benchmark.py \
    --signal-dir . --checkpoint "$CKPT" \
    --device cuda --batch-size "$BATCH" --num-workers 3 \
    --max-reads "$READS" --out "$MX/edge_for_energy.json" \
    2>&1 | grep -E "reads in|reads/s|peak resident"
end=$(date +%s.%N)

kill $TS 2>/dev/null || true
sleep 1

load=$(grep -oE "VDD_IN [0-9]+mW" /tmp/load.log | awk '{s+=$2+0; n++} END {if(n) printf "%.0f", s/n}')
# +0 forces a numeric comparison. Without it awk compares "9991mW" against
# "7802mW" as strings, so the peak came out below the mean, which is how the
# bug announced itself.
peak=$(grep -oE "VDD_IN [0-9]+mW" /tmp/load.log | awk '{v=$2+0; if(v>m) m=v} END {printf "%.0f", m}')

python3 - "$idle" "$load" "$peak" "$start" "$end" "$READS" "$mode" "$OUT" "$CKPT" <<'PY'
import json, sys
idle, load, peak = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
dt = float(sys.argv[5]) - float(sys.argv[4])
reads, mode, out = int(sys.argv[6]), sys.argv[7], sys.argv[8]

# The benchmark's own timer excludes start-up; this wall time includes it, so
# the energy figure is slightly pessimistic, which is the safe direction.
total_j = load / 1000.0 * dt
marg_j = max(load - idle, 0) / 1000.0 * dt

rec = {
    "experiment": "energy_per_read",
    "checkpoint": sys.argv[9] if len(sys.argv) > 9 else None,
    "power_mode": mode,
    "reads": reads,
    "wall_s": round(dt, 2),
    "idle_mw": idle, "mean_mw_under_load": load, "peak_mw": peak,
    "total_energy_j": round(total_j, 1),
    "joules_per_read_total": round(total_j / reads, 5),
    "joules_per_read_marginal": round(marg_j / reads, 5),
    "reads_per_joule_total": round(reads / total_j, 1) if total_j else None,
    "note": ("Total includes idle draw and start-up, which is what a "
             "deployment pays. Marginal is the work alone. Wall time here "
             "covers process start-up, so both are slightly pessimistic."),
}
print()
print(f"  idle {idle:.0f} mW, mean under load {load:.0f} mW, peak {peak:.0f} mW")
print(f"  {reads} reads in {dt:.1f} s, {total_j:.0f} J total")
print(f"  energy per read: {rec['joules_per_read_total']*1000:.2f} mJ total, "
      f"{rec['joules_per_read_marginal']*1000:.2f} mJ marginal")
print(f"  reads per joule: {rec['reads_per_joule_total']}")
json.dump(rec, open(out, "w"), indent=2)
print(f"\nwrote {out}")
PY
