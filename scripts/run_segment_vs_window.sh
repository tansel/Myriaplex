#!/usr/bin/env bash
# Is the barcode enough on its own?
#
# The fixed window that wins the scan is skip 1000, window 8192, at validation
# EER 0.0033. The adapter, found independently by two methods, ends near sample
# 3,500. So that window carries roughly 5,700 samples of signal after the
# barcode, and something in there is worth a sixfold improvement over a 4,096
# window. Either it is context that helps the encoder read the barcode, or it is
# the transcript and the encoder is identifying the library.
#
# Cropping each read to its own detected adapter answers it directly. The
# encoder then sees the barcode and nothing after it, so:
#
#   comparable EER   the barcode carries the signal, the longer window was
#                    helping the encoder use it, and segmentation is a viable
#                    preprocessing step that removes the ambiguity for free.
#   much worse EER   the extra signal was doing the work. Accuracy on the fixed
#                    window is then not a measurement of barcode discrimination
#                    alone, and the paper has to say so.
#
# Three pads because the detector's boundary is approximate and a pad of zero
# risks clipping the barcode itself.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec >>logs/segment_vs_window.log 2>&1
say(){ echo "[$(date -Is)] $*"; }
PY=.venv/bin/python

say "=== waiting for other GPU work ==="
while pgrep -f "run_rna004_analysi[s]|run_content_leakag[e]|train_encode[r]" >/dev/null; do
  sleep 120
done
say "GPU free"

for spec in "auto:0" "auto:200" "auto:500"; do
  chem="${spec%%:*}"; pad="${spec##*:}"
  tag="rna004_seg_pad${pad}"
  if ls results/p2_train_*"${tag}".json >/dev/null 2>&1; then
    say "  $tag done, skipping"; continue
  fi
  say "--- segmented, pad $pad ---"
  # Window 8192 so the padded crop has room; a shorter adapter simply leaves
  # the rest masked, which is what the mask is for.
  $PY benchmarks/p2_encoder/train_encoder.py \
      --manifest results/manifest_drb004.npz --protocol cross_run \
      --window 8192 --skip 0 --segment "$chem" --segment-pad "$pad" \
      --epochs 4 --seed 0 --tag "$tag" || say "  !!! $tag failed"
done

say "=== comparison ==="
$PY - <<'PY'
import glob, json, os, re
R = os.path.expanduser("~/Dev/Myriaplex/results")
def eer(pat):
    out = []
    for f in sorted(glob.glob(os.path.join(R, pat))):
        d = json.load(open(f))
        h = (d.get("result") or {}).get("history") or []
        e = [x.get("val_eer") for x in h if x.get("val_eer") is not None]
        if e:
            out.append((os.path.basename(f), min(e), h[-1].get("train_acc")))
    return out
print(f"{'arm':<46}{'val EER':>10}{'train acc':>11}")
for f, e, a in eer("p2_train_*rna004_scan_s1000_w8192.json"):
    print(f"{'fixed window 1000/8192':<46}{e:>10.4f}{a or 0:>11.4f}")
for f, e, a in eer("p2_train_*rna004_scan_s1000_w4096.json"):
    print(f"{'fixed window 1000/4096':<46}{e:>10.4f}{a or 0:>11.4f}")
for f, e, a in sorted(eer("p2_train_*rna004_seg_pad*.json")):
    pad = re.search(r"pad(\d+)", f).group(1)
    print(f"{'adapter-cropped, pad ' + pad:<46}{e:>10.4f}{a or 0:>11.4f}")
PY
say "=== done ==="
