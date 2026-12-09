#!/usr/bin/env bash
# Fetch SeqTagger CRG test fast5 (same files as the local Mac copies).
B=https://public-docs.crg.es/enovoa/public/seqtagger/test_data
cd "$(cd "$(dirname "$0")/.." && pwd)/data" || exit 1
mkdir -p seqtagger_rna002 seqtagger_rna004
wget -c -q --no-check-certificate -P seqtagger_rna002 "$B/RNA002/PAO92242_pass_4bc41f0b_88f52c33_0.fast5" &
wget -c -q --no-check-certificate -P seqtagger_rna002 "$B/RNA002/PAO92242_pass_4bc41f0b_88f52c33_1.fast5" &
wget -c -q --no-check-certificate -P seqtagger_rna004 "$B/RNA004/batch0.fast5" &
wget -c -q --no-check-certificate -P seqtagger_rna004 "$B/RNA004/batch1.fast5" &
wait
