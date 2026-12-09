#!/usr/bin/env bash
# Rerun sweep arms that produced no record.
#
# Kept separate from run_hp_sweep.sh rather than added to it, for a reason worth
# writing down. Bash reads a script by file offset as it executes, so editing a
# running script can make it resume at the wrong byte and execute a fragment of
# a command. Adding a retry pass to the sweep while the sweep was running was a
# mistake; this file exists so nothing running is ever edited underneath itself.
#
# The arm this was written for, subc1, completed all twenty epochs and then died
# during evaluation when the OOM killer took a dataloader worker holding 7.79 GB.
# Eight of those exhausted a 62 GB machine and took dbus-daemon with them.
# train.py now caps evaluation at three workers, so a retry should survive where
# the first attempt did not.
#
# Safe to run at any time and as often as you like: an arm with a record is
# skipped, so this does nothing when everything already succeeded.
set -uo pipefail

cd "$(cd "$(dirname "$0")/.." && pwd)" || exit 1
mkdir -p results logs
exec >> logs/retry_arms.log 2>&1
echo "=================================================================="
echo "=== retry pass started $(date -Is) ==="

SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-20}"
CAP="${CAP:-200000}"
MANIFEST="${MANIFEST:-results/manifest_r1r2_all_nvme.npz}"
[ -f "$MANIFEST" ] || MANIFEST=results/manifest_r1r2_all.npz
GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"

TRAIN_RUNS=GNXM190404,GNXM192405,GNXM194412,GNXM195413
VAL_RUNS=GNXM375544
TEST_RUNS=GNXM374544

# Half-aware, because the two machines cannot see each other's results. Without
# this filter a retry on one box would rerun the six arms that succeeded on the
# other, doubling the work and producing duplicate records for the same arm.
HALF="${HALF:-all}"
ARMS_A=(
  "baseline|" "dropout0.1|--dropout 0.1" "dropout0.2|--dropout 0.2"
  "wd0.15|--weight-decay 0.15" "wd0.01|--weight-decay 0.01"
  "margin0.35|--margin 0.35"
)
ARMS_B=(
  "margin0.1|--margin 0.1" "subc1|--subcenters 1" "subc6|--subcenters 6"
  "dwell0.8|--dwell-sigma 0.8" "lr1e-4|--lr 0.0001" "epochs40|EPOCHS=40"
)
case "$HALF" in
  a) ARMS=("${ARMS_A[@]}") ;;
  b) ARMS=("${ARMS_B[@]}") ;;
  *) ARMS=("${ARMS_A[@]}" "${ARMS_B[@]}") ;;
esac
echo "half=$HALF, ${#ARMS[@]} arms in scope"

# Wait for whatever is on the GPU rather than contending with it. Bracketed so
# the pattern cannot match this script's own command line.
# Long enough to outlast the whole queue ahead of it. The first version capped
# the wait at six hours, which expired while C5 was still running, so the two
# arms it existed to rescue would silently never have been retried. A waiter
# that gives up before its turn is worse than no waiter, because it looks armed.
echo "waiting for the GPU (up to 24 hours)"
for _ in $(seq 1 2880); do
    pgrep -f "train_encode[r]|run_scalin[g]" > /dev/null 2>&1 || break
    sleep 30
done

missing=0
for entry in "${ARMS[@]}"; do
    IFS="|" read -r name flags <<< "$entry"
    tag="hp_${name}_seed${SEED}"
    ls results/p2_train_*"${tag}".json > /dev/null 2>&1 && continue

    ep="$EPOCHS"
    if [[ "$flags" == EPOCHS=* ]]; then ep="${flags#EPOCHS=}"; flags=""; fi

    avail=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
    if [ "${avail:-0}" -lt 20 ]; then
        echo "!!! only ${avail} GB free, refusing to start $name. Each arm writes "
        echo "    about 300 MB of checkpoint and embeddings, and a disk that "
        echo "    fills mid-write leaves a truncated record that looks valid."
        break
    fi

    missing=$((missing + 1))
    echo
    echo "--- retrying $name, epochs=$ep, flags='${flags}' $(date -Is) ---"
    # shellcheck disable=SC2086
    .venv/bin/python benchmarks/p2_encoder/train_encoder.py \
        --manifest "$MANIFEST" --protocol named_runs \
        --runs-train "$TRAIN_RUNS" --runs-val "$VAL_RUNS" --runs-test "$TEST_RUNS" \
        --n-barcodes 0 --seed "$SEED" --epochs "$ep" \
        --max-train-reads "$CAP" $flags --tag "$tag" \
        || echo "!!! $name failed on retry too"
done

echo
echo "retried $missing arm(s)"
.venv/bin/python benchmarks/p6_ablations/collect_hp_sweep.py --seed "$SEED" \
    || echo "!!! collection failed"
echo "=== retry pass done $(date -Is) ==="
