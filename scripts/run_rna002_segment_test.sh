#!/usr/bin/env bash
# Does the SCBC encoder read the barcode, or the construct behind it?
#
# This matters more than the RNA004 version. Each SCBC barcode is ligated to a
# different curlcake construct, so transcript content differs by barcode by
# design. That design is what makes ground truth possible and it is exactly what
# a model could learn instead. The splice test says the tail carries real
# barcode-discriminative signal, 0.706 following the barcode against 0.119
# following a swapped tail, so the question is how much the headline numbers owe
# to it.
#
# Four arms, all cross-run so they are comparable to the paper's figures:
#
#   fixed      the deployed window, 1000/8192. The reference.
#   segmented  cropped to each read's own adapter. Barcode and nothing after.
#   post_bc    a window starting after the adapter. Content and no barcode.
#   far_bc     deeper into the transcript still.
#
# Reading it: if segmented matches fixed, the barcode carries the result. If
# post_bc is also high, content alone suffices and the fixed window's number is
# a mixture. Both can be true at once, which is what the splice test suggests.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
exec >>logs/rna002_segment_test.log 2>&1
say(){ echo "[$(date -Is)] $*"; }
PY=.venv/bin/python
MAN=results/manifest_r1r2_1to24.npz

[ -f "$MAN" ] || { say "!!! no manifest at $MAN"; exit 1; }
while pgrep -f "train_encode[r]|run_scalin[g]" >/dev/null; do sleep 60; done

run() {  # tag, extra args
  local tag="$1"; shift
  if ls results/p2_train_*"${tag}".json >/dev/null 2>&1; then
    say "  $tag done, skipping"; return
  fi
  say "--- $tag ---"
  $PY benchmarks/p2_encoder/train_encoder.py \
      --manifest "$MAN" --protocol cross_run \
      --epochs 4 --seed 0 --tag "$tag" "$@" || say "  !!! $tag failed"
}

run rna002_seg_fixed     --window 8192 --skip 1000
run rna002_seg_cropped   --window 8192 --skip 0 --segment RNA002 --segment-pad 200
run rna002_seg_post_bc   --window 8192 --skip 10000
run rna002_seg_far_bc    --window 8192 --skip 16000

say "=== comparison ==="
$PY - <<'PY'
import glob, json, os
R = os.path.expanduser("~/Dev/Myriaplex/results")
labels = {"fixed": "deployed window 1000/8192",
          "cropped": "cropped to the adapter",
          "post_bc": "after the adapter, skip 10000",
          "far_bc": "deep in the transcript, skip 16000"}
print(f"  {'arm':<34}{'val EER':>10}{'train acc':>11}")
for k, lbl in labels.items():
    fs = sorted(glob.glob(os.path.join(R, f"p2_train_*rna002_seg_{k}.json")))
    if not fs:
        print(f"  {lbl:<34}{'pending':>10}")
        continue
    d = json.load(open(fs[-1]))
    h = (d.get("result") or {}).get("history") or []
    e = [x.get("val_eer") for x in h if x.get("val_eer") is not None]
    print(f"  {lbl:<34}{min(e) if e else float('nan'):>10.4f}"
          f"{(h[-1].get('train_acc') if h else 0) or 0:>11.4f}")
PY
say "=== done ==="
