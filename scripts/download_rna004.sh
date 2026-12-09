#!/usr/bin/env bash
# download_rna004.sh — Fetch RNA004 test data with ground-truth labels for
# the CEAO benchmark, matching the wget flags recommended by the SeqTagger
# upstream README. Run from the repo root.
#
# Usage: ./download_rna004.sh [output_dir]
#   output_dir defaults to ./benchmark_data

set -euo pipefail

OUT="${1:-./benchmark_data}"
mkdir -p "$OUT"
cd "$OUT"

echo "[CEAO bench] Output dir: $(pwd)"

# ---- TLS verification for the CRG mirror ---------------------------------
# public-docs.crg.es presents a cert chain that is missing intermediates in
# many default trust stores (notably Homebrew wget on macOS), producing:
#   "Unable to locally verify the issuer's authority."
# Default behaviour here is to skip verification *for the CRG host only*.
# To re-enable verification, install an up-to-date CA bundle:
#   brew install ca-certificates
#   export SSL_CERT_FILE=$(brew --prefix)/etc/ca-certificates/cert.pem
# and run with:
#   CRG_VERIFY_TLS=1 ./download_rna004.sh
CRG_WGET_TLS=()
if [[ "${CRG_VERIFY_TLS:-0}" != "1" ]]; then
    CRG_WGET_TLS+=(--no-check-certificate)
    echo "[CEAO bench] Note: TLS verification disabled for public-docs.crg.es"
    echo "            (cert chain incomplete in default trust store)."
    echo "            Set CRG_VERIFY_TLS=1 to re-enable verification."
fi

# ---- 1. SeqTagger CRG public test data: RNA004 only -----------------------
# The directory layout is: test_data/RNA004/<flowcell>/<bc_NN>/*.pod5
# With ground truth = barcode subdirectory name.
echo "[1/3] SeqTagger CRG RNA004 test data"
mkdir -p seqtagger_test_data
wget --show-progress -r -c -nc -np -nH --cut-dirs=3 \
     --reject="index.html*" \
     "${CRG_WGET_TLS[@]}" \
     -P seqtagger_test_data \
     https://public-docs.crg.es/enovoa/public/seqtagger/test_data/RNA004/

# ---- 2. SeqTagger barcode reference TSVs ----------------------------------
# Maps bc_NN labels to canonical barcode DNA sequences.
echo "[2/3] Barcode reference TSVs"
mkdir -p barcode_refs
for model in b04_RNA004 b96_RNA004; do
    wget -q -O "barcode_refs/${model}.barcodes.tsv" \
        "https://raw.githubusercontent.com/novoalab/SeqTagger/main/models/${model}/barcodes.tsv"
done

# ---- 3. (Optional) WarpDemuX RNA004 ENA filereport ------------------------
# Fetches just the metadata; pass --include-warpdemux to ceao_benchmark.py
# download to actually pull the raw runs (PRJEB84366).
echo "[3/3] WarpDemuX ENA filereport (PRJEB84366) - metadata only"
mkdir -p warpdemux_rna004
wget -q -O warpdemux_rna004/filereport.tsv \
    "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJEB84366&result=read_run&fields=run_accession,fastq_ftp,submitted_ftp,sample_alias,library_name&format=tsv"

cat <<EOF

[CEAO bench] Done.

Tree:
  $(pwd)/
    seqtagger_test_data/RNA004/<flowcell>/bc_NN/*.pod5    (4-bc + 96-bc)
    barcode_refs/{b04,b96}_RNA004.barcodes.tsv
    warpdemux_rna004/filereport.tsv                       (metadata)

Next:
  python3 ceao_benchmark.py manifest \\
      --in $(pwd) --out manifest.rna004.tsv

  python3 ceao_benchmark.py run --manifest manifest.rna004.tsv \\
      --tool ceao --chemistry RNA004 --barcode-set b04 \\
      --ceao-bin ./ceao --ceao-model models/ceao_b04_RNA004.engine

  python3 ceao_benchmark.py evaluate --manifest manifest.rna004.tsv \\
      --predictions predictions/ceao.RNA004.b04.predictions.tsv \\
      --confusion-matrix cm_b04_rna004.tsv \\
      --bootstrap 1000

EOF
