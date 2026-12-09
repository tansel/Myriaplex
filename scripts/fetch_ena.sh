#!/usr/bin/env bash
# Fetch WarpDemuX RNA004 raw signal runs (PRJEB84366) in parallel, resumable.
cd "$(cd "$(dirname "$0")/.." && pwd)/data/warpdemux_rna004" || exit 1

# One fetcher at a time. Two wget -c processes writing the same file produce a
# file of exactly the right length whose contents fail their CRC, which is how
# four of these runs were corrupted the first time round.
exec 9> .fetch.lock
if ! flock -n 9; then
    echo "another fetch is already running, leaving it alone"
    exit 0
fi
URLS="
ERR141/ERR14127378/seq_run_1.tar.gz
ERR141/ERR14127379/seq_run_2.tar.gz
ERR141/ERR14127380/seq_run_3.tar.gz
ERR141/ERR14126152/seq_run_4.tar.gz
ERR141/ERR14127381/seq_run_5.tar.gz
ERR141/ERR14127382/seq_run_6.tar.gz
ERR147/ERR14759300/repl2_Celegans_tRNA_BC05_pod5.tar.gz
"
for u in $URLS; do
  f=$(basename "$u")
  nohup wget -c -q -O "$f" "https://ftp.sra.ebi.ac.uk/vol1/run/$u" > "wget_$f.log" 2>&1 &
done
wait

# Verify against the checksums ENA publishes. gzip -t only catches damage that
# breaks the compression stream; an md5 against the source is the actual
# end-to-end check, and it is what caught seq_run_1 arriving at full length
# with the wrong contents.
if wget -q -O /tmp/ena_md5.tsv "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJEB84366&result=read_run&fields=run_accession,submitted_ftp,submitted_md5&format=tsv"; then
    awk -F'\t' 'NR>1 && $2 ~ /tar.gz/ {n=split($2,a,"/"); print $3"  "a[n]}' \
        /tmp/ena_md5.tsv > /tmp/ena.md5
    echo "--- checksum against ENA ---"
    for f in *.tar.gz; do
        [ -e "$f" ] || continue
        grep " $f\$" /tmp/ena.md5 > /tmp/one.md5 || continue
        if md5sum -c /tmp/one.md5 > /dev/null 2>&1; then
            echo "OK   $f"
        else
            echo "BAD  $f (does not match ENA, delete and refetch)"
        fi
    done
fi
