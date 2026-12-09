#!/usr/bin/env bash
# Seeds 1 and 2 of the sim-to-real probe.
#
# The probe is the last single-seed foundation in the paper and it carries a
# strong negative claim: a simulated reference sits closer to other barcodes'
# real reads than to its own. C3 and C5 both reversed when seeds were added, so
# this one should not be trusted at n=1 either.
#
# Waits for the scaling rerun and the sub-centre run to release the card.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec >>logs/simtoreal_reseed.log 2>&1

echo "=== queued $(date -Is) ==="
# Same completion-condition wait as the scaling rerun, for the same reason.
scripts/wait_for.sh "results/p5_scaling_*rescored_seed*.json" 3
echo "--- GPU free, starting $(date -Is) ---"

FASTA=tools/SeqTagger/models/b96_RNA002/barcodes.fa
MAN=results/manifest_r1r2_1to24.npz

for seed in 1 2; do
  ckpt=$(ls -t results/p2_train_*c3_hold6_seed${seed}_checkpoint.pt 2>/dev/null | head -1)
  emb=$(ls -t results/p2_train_*c3_hold6_seed${seed}_embeddings.npz 2>/dev/null | head -1)
  if [ -z "$ckpt" ] || [ -z "$emb" ]; then
    echo "!!! seed $seed: missing checkpoint or embeddings, skipping"
    continue
  fi
  echo "--- seed $seed $(date -Is) ---"
  echo "    checkpoint $ckpt"
  .venv/bin/python benchmarks/p6_ablations/sim_to_real_probe.py \
      --checkpoint "$ckpt" --embeddings "$emb" --manifest "$MAN" \
      --fasta "$FASTA" --profile rna-r9-min --seed "$seed" \
      --tag "real_full_seed${seed}"
  rc=$?
  [ $rc -eq 0 ] || echo "!!! seed $seed failed rc=$rc"
done

echo "=== done $(date -Is) ==="
ls results/sim_to_real_*real_full_seed*.json 2>/dev/null | wc -l | xargs echo "new records:"
