#!/usr/bin/env bash
# Rerun the vocabulary scaling curve with the classifier scored on the held-out
# run. The previous curve scored it on training accuracy, so C2 has no valid
# comparison until this finishes.
#
# Waits for the sub-centre run to release the GPU rather than contending with
# it, because a contended card is what produced four different throughput
# numbers earlier in this project.
set -u
cd "$(dirname "$0")/.." || exit 1
LOG=logs/scaling_rerun.log
mkdir -p logs
exec >>"$LOG" 2>&1

echo "=== queued $(date -Is) ==="
# Waits on the completion condition rather than the training process, which
# exits between seeds and once let this start while subc1 was still running.
scripts/wait_for.sh "results/p3_index_*subc1_seed*.json" 3
echo "--- GPU free, starting $(date -Is) ---"

for seed in 0 1 2; do
  echo "--- seed $seed $(date -Is) ---"
  .venv/bin/python benchmarks/p5_scaling/run_scaling.py \
      --manifest results/manifest_r1r2_all.npz \
      --seed "$seed" \
      --tag "rescored_seed${seed}"
  rc=$?
  [ $rc -eq 0 ] || echo "!!! seed $seed failed rc=$rc"
done

echo "=== done $(date -Is) ==="
n=$(ls results/p5_scaling_*rescored_seed*.json 2>/dev/null | wc -l)
echo "records: ${n}/3"
