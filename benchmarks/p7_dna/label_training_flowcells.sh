#!/bin/bash
# Alignment labels for the two training flow cells.
#
# The DNA model reaches 0.9909 accuracy against plasmid identity while
# agreeing with Dorado on 0.9995 of reads, and 0.86% of reads are ones where
# it and Dorado are wrong together (the 14,177 reads of Table 9, barcode69 and
# barcode75 excluded). The error is inherited from the training
# label, not produced by the method. Labelling the training flow cells by
# alignment lets the same architecture be trained on what the molecule is
# rather than on what Dorado called it.
#
# Run one flow cell at a time: each uses seven workers and the box has eight
# cores, so running both at once would just thrash.
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=~/Dev/Myriaplex/.venv/bin/python
for fc in FBC27737 FBC27807; do
  out="results/dna_true_labels_${fc}.json"
  if [ -f "$out" ]; then echo "  $fc already labelled"; continue; fi
  echo "  == labelling $fc  $(date '+%H:%M:%S')"
  "$PY" benchmarks/p7_dna/true_labels_by_alignment.py \
    --flowcell "$fc" --work /media/tansel/FastData/plasmid_labels \
    --out "$out" >> ~/align_train.out 2>&1 \
    && echo "    done $(date '+%H:%M:%S')" || echo "    FAILED"
done
echo TRAINING_LABELS_DONE
