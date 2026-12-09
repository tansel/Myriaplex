#!/bin/bash
# Fetch ONT's plasmid_2025.04 (SQK-RBK114-96, DNA) for the DNA barcode test.
#
#   fetch_plasmid.sh start|status|stop|kill
#
# Two things are fetched per flow cell. The POD5 raw signal is downloaded, since
# the encoder needs the current trace. The per-barcode FASTQ is NOT downloaded:
# only its read identifiers are wanted, so it is streamed and reduced to a
# read_id -> barcode table in flight, which saves about 12 GB per flow cell and
# most of the time.
#
# Resumable and interruptable throughout, because campus drops and because
# nobody should have to restart 120 GB. Every file is verified against the
# length S3 reports, and a short file is resumed by byte offset rather than
# refetched.
set -u
BASE="https://ont-open-data.s3.eu-west-1.amazonaws.com"
PREFIX="plasmid_2025.04"
DEST="${PLASMID_DEST:-/media/tansel/FastData/plasmid_2025.04}"
# All four flow cells: two replicate-1 and two replicate-2, which allows
# training on one replicate and reporting on the other.
FLOWCELLS="${PLASMID_FLOWCELLS:-FBC27737_rep1 FBC27807_rep1 FBC24981_rep2 FBC27848_rep2}"
# Single-stream S3 from campus runs at about 2 MB/s, eight streams at about 7.6.
# The link, not the disk, is the constraint, so files are fetched concurrently.
PAR="${PLASMID_PARALLEL:-8}"
CTRL="$HOME/.plasmid_fetch"; PIDF="$CTRL/pid"; STOPF="$CTRL/stop"; LOG="$CTRL/fetch.log"
mkdir -p "$CTRL"

log(){ printf '[%s] %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "$LOG"; }
remote_size(){ curl -sI --max-time 60 "$BASE/$1" | awk 'tolower($1)=="content-length:"{gsub(/\r/,"");print $2}'; }
list_keys(){ # $1 = prefix, prints keys, following continuation tokens
  local p="$1" tok="" url r
  while :; do
    url="$BASE/?list-type=2&max-keys=1000&prefix=$p"
    [ -n "$tok" ] && url="$url&continuation-token=$(printf %s "$tok" | sed 's/+/%2B/g;s|/|%2F|g;s/=/%3D/g')"
    r=$(curl -s --max-time 90 "$url") || return 1
    printf '%s' "$r" | tr '<' '\n' | grep '^Key>' | sed 's|Key>||'
    tok=$(printf '%s' "$r" | tr '<' '\n' | grep '^NextContinuationToken>' | sed 's|NextContinuationToken>||' | head -1)
    [ -z "$tok" ] && break
  done
}

case "${1:-start}" in
  stop)   touch "$STOPF"; echo "  stop flag set, will exit after the current file"; exit 0 ;;
  kill)   [ -f "$PIDF" ] && { p=$(cat "$PIDF"); pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; echo "  signalled $p"; } || echo "  not running"; exit 0 ;;
  status)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "  running, pid $(cat "$PIDF")"; else echo "  not running"; fi
    for fc in $FLOWCELLS; do
      d="$DEST/raw/$fc"
      n=$(ls "$d"/*.pod5 2>/dev/null | wc -l | tr -d ' ')
      sz=$(du -sh "$d" 2>/dev/null | cut -f1)
      lab="$DEST/labels/${fc}.tsv"
      ln=$( [ -f "$lab" ] && wc -l < "$lab" | tr -d ' ' || echo 0 )
      printf "  %-16s %3s pod5  %-7s  labels %s reads\n" "$fc" "${n:-0}" "${sz:-0}" "$ln"
    done
    exit 0 ;;
  start) : ;;
  *) echo "usage: fetch_plasmid.sh {start|status|stop|kill}"; exit 2 ;;
esac

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "  already running"; exit 1; fi
rm -f "$STOPF"; echo $$ > "$PIDF"
XFER=""
cleanup(){ [ -n "$XFER" ] && { pkill -P "$XFER" 2>/dev/null; kill "$XFER" 2>/dev/null; }; rm -f "$PIDF"; }
trap 'log "signal received, stopping (partials are kept)"; cleanup; exit 130' TERM INT
trap cleanup EXIT

mkdir -p "$DEST/raw" "$DEST/labels"
log "fetching $FLOWCELLS into $DEST"

for fc in $FLOWCELLS; do
  [ -f "$STOPF" ] && { log "stop flag set"; exit 0; }
  bc_fc="${fc%%_rep*}"                      # basecall tree drops the _repN suffix
  mkdir -p "$DEST/raw/$fc"

  # ---- labels, streamed; the FASTQ is never written to disk ----
  lab="$DEST/labels/${fc}.tsv"
  if [ ! -s "$lab" ]; then
    log "$fc: extracting read ids from the per-barcode FASTQ (streamed, $PAR at a time)"
    # One stream runs at about 2 MB/s and there are roughly 11 GB of FASTQ per
    # flow cell, so these are fetched concurrently. Each barcode writes its own
    # file: concurrent appends to one file would interleave once awk's output
    # exceeds a pipe buffer.
    tmpd="$DEST/labels/.tmp_$fc"; rm -rf "$tmpd"; mkdir -p "$tmpd"
    running=0
    while read -r k; do
      [ -f "$STOPF" ] && break
      bc=$(printf '%s' "$k" | grep -oE 'barcode[0-9]+|unclassified' | head -1)
      [ -n "$bc" ] || continue
      ( curl -s --max-time 7200 "$BASE/$k" \
          | awk -v b="$bc" 'NR%4==1 {id=substr($1,2); print id "\t" b}' \
          > "$tmpd/$bc.tsv" ) &
      running=$((running+1))
      if [ "$running" -ge "$PAR" ]; then wait -n 2>/dev/null || wait; running=$((running-1)); fi
    done < <(list_keys "$PREFIX/basecalls/sup/$bc_fc/" | grep '\.fastq$')
    wait
    if [ -f "$STOPF" ]; then log "  stopped during label extraction, partials kept"; exit 0; fi
    cat "$tmpd"/*.tsv > "$lab.part" 2>/dev/null
    mv "$lab.part" "$lab"; rm -rf "$tmpd"
    log "  $(wc -l < "$lab") labelled reads for $fc"
  else
    log "$fc: labels already present ($(wc -l < "$lab") reads)"
  fi

  # ---- POD5, resumable ----
  mapfile -t keys < <(list_keys "$PREFIX/raw/$fc/pod5/" | grep '\.pod5$')
  log "$fc: ${#keys[@]} pod5 files"
  running=0
  for k in "${keys[@]}"; do
    [ -f "$STOPF" ] && { log "stop flag set, waiting for in-flight files"; wait; exit 0; }
    f="$DEST/raw/$fc/$(basename "$k")"
    want=$(remote_size "$k"); [ -n "$want" ] || { log "  no size for $(basename "$k"), skipping this sweep"; continue; }
    have=$( [ -f "$f" ] && stat -c%s "$f" 2>/dev/null || echo 0 )
    [ "$have" = "$want" ] && continue
    ( curl -sS --max-time 14400 -C - -o "$f" "$BASE/$k" >/dev/null 2>&1
      now=$( [ -f "$f" ] && stat -c%s "$f" 2>/dev/null || echo 0 )
      [ "$now" = "$want" ] || echo "    short: $(basename "$k") $now of $want" >> "$LOG" ) &
    running=$((running+1))
    if [ "$running" -ge "$PAR" ]; then wait -n 2>/dev/null || wait; running=$((running-1)); fi
  done
  wait
  log "  $fc: pass done"
done

bad=0
for fc in $FLOWCELLS; do
  for k in $(list_keys "$PREFIX/raw/$fc/pod5/" | grep '\.pod5$'); do
    f="$DEST/raw/$fc/$(basename "$k")"
    w=$(remote_size "$k"); h=$( [ -f "$f" ] && stat -c%s "$f" 2>/dev/null || echo 0 )
    [ "$w" = "$h" ] || bad=$((bad+1))
  done
done
[ "$bad" = 0 ] && log "FETCH_COMPLETE" || log "FETCH_INCOMPLETE ($bad files short, rerun to resume)"
