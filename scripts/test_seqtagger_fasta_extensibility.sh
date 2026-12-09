#!/usr/bin/env bash
# Can SeqTagger demultiplex a barcode by editing a FASTA, without retraining?
#
# This tests the premise the paper rests on. SeqTagger basecalls the barcode
# region with a Bonito CRF to nucleotides and then matches the sequence against
# barcodes.fa, so its vocabulary might be extensible by editing that file. If it
# is, "every competitor needs retraining to add a barcode" is false for the
# strongest competitor and the claim has to go.
#
# Three conditions, same reads and same GPU throughout.
#
#   baseline  b96 weights, b96 FASTA. Reproduces the published comparison.
#   truncated b96 weights, FASTA cut to barcodes 1 to 12. If the vocabulary is
#             FASTA-driven, reads from 13 to 24 should stop being assigned to
#             their true barcode. If accuracy on 1 to 12 holds, the FASTA
#             controls the vocabulary and the weights do not enumerate it.
#   crossset  b04 weights with the b96 FASTA. b04 was trained on the four BC
#             barcodes, a different oligo design from SCBC. If it demultiplexes
#             SCBC reads from the FASTA alone, the vocabulary is genuinely open
#             and our central claim is wrong. If it collapses, the weights are
#             specific to the barcode set they were trained on and the claim
#             stands.
#
# The third is the decisive one. The first two establish that the harness works
# and that the FASTA is read at all.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec >>logs/seqtagger_fasta_test.log 2>&1
say() { echo "[$(date -Is)] $*"; }

IMAGE="${IMAGE:-lpryszcz/seqtagger@sha256:c8290e5373c2e210fbec03a23915172c28fc03dcbd1ba3266a61c088c5c2bb40}"
POD5="${POD5:-data/pod5/GNXM190404}"
DEV="${DEV:-1}"
WORK=/tmp/st_fasta_test
# Labels come from the manifest, which is the source used everywhere else in
# the paper, rather than from binned.tsv. The binned tables live on the campus
# box, which is not reliably reachable, and using the manifest also removes a
# second label source that could silently disagree.
TRUTH="${TRUTH:-data/labels/manifest_truth_1to24.tsv}"

[ -d "$POD5" ] || { say "!!! no pod5 at $POD5"; exit 1; }
[ -f "$TRUTH" ] || { say "!!! no ground truth at $TRUTH"; exit 1; }

say "=== waiting for the GPU work to finish ==="
while pgrep -f "run_scalin[g].py" >/dev/null || pgrep -f "train_encode[r]" >/dev/null; do
  sleep 60
done
say "GPU free"

rm -rf "$WORK"; mkdir -p "$WORK"
say "=== extracting the shipped models from the image ==="
# -L to follow symlinks. The shipped model names are links into versioned
# directories (b96_RNA002 -> v1/b96_RNA002), so a plain cp -r copies a dangling
# link and every later step fails on a missing barcodes.fa.
docker run --rm --entrypoint sh -v "$WORK:/out" "$IMAGE" \
  -c "cp -rL /opt/app/models/b96_RNA002 /opt/app/models/b04_RNA002 /out/ && chmod -R u+w /out" || {
    say "!!! could not extract models"; exit 1; }
for m in b96_RNA002 b04_RNA002; do
  [ -f "$WORK/$m/barcodes.fa" ] || { say "!!! $m/barcodes.fa missing after extraction"; exit 1; }
  say "  extracted $m: $(grep -c '^>' "$WORK/$m/barcodes.fa") barcodes"
done

# baseline: untouched
cp -r "$WORK/b96_RNA002" "$WORK/baseline"

# truncated: same weights, FASTA cut to the first 12 SCBC barcodes
cp -r "$WORK/b96_RNA002" "$WORK/truncated"
.venv/bin/python - <<'PY'
import re
src = "/tmp/st_fasta_test/b96_RNA002/barcodes.fa"
dst = "/tmp/st_fasta_test/truncated/barcodes.fa"
keep, out, name = 12, [], None
for line in open(src):
    if line.startswith(">"):
        name = line[1:].strip()
        n = re.search(r"(\d+)", name)
        take = n and int(n.group(1)) <= keep
    if take: out.append(line)
open(dst, "w").write("".join(out))
print(f"  truncated FASTA holds {sum(1 for l in out if l.startswith('>'))} sequences")
PY
rm -f "$WORK/truncated/barcodes.fa.fai"

# crossset: b04 weights and config, b96 FASTA
cp -r "$WORK/b04_RNA002" "$WORK/crossset"
cp "$WORK/b96_RNA002/barcodes.fa" "$WORK/crossset/barcodes.fa"
cp "$WORK/b96_RNA002/barcodes.tsv" "$WORK/crossset/barcodes.tsv" 2>/dev/null || true
rm -f "$WORK/crossset/barcodes.fa.fai"

for cond in baseline truncated crossset; do
  say "--- $cond ---"
  say "    $(grep -c '^>' "$WORK/$cond/barcodes.fa") barcode sequences, weights $(ls "$WORK/$cond" | grep -o 'weights_[0-9]*' | head -1)"
  rm -rf "/tmp/st_out_$cond"; mkdir -p "/tmp/st_out_$cond"
  t0=$(date +%s.%N)
  docker run --rm --gpus "device=$DEV" \
      -v "$PWD/$POD5:/data:ro" -v "/tmp/st_out_$cond:/out" \
      -v "$WORK/$cond:/opt/app/models/testkit:ro" \
      "$IMAGE" run -i /data -o /out -k models/testkit \
      > "/tmp/st_fasta_${cond}.log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  say "    rc=$rc wall $(echo "$t1 - $t0" | bc)s"
  [ $rc -eq 0 ] || say "    !!! see /tmp/st_fasta_${cond}.log"
done

say "=== scoring ==="
.venv/bin/python scripts/score_seqtagger_fasta_test.py --truth "$TRUTH"
say "done"
