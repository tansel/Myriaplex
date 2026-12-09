#!/usr/bin/env python3
"""Export reads from any manifest into the signal inspector.

The original exporter read fast5 from a hardcoded directory layout, so it could
not show the RNA004 POD5 data at all. This one goes through the manifest and
SignalReader, which means it works for fast5, blow5 and pod5 alike, and it picks
reads by barcode so the page shows a balanced set rather than whatever came
first.

The viewer is the tool that caught the Phase 2 window bug, where the analysis
window covered 45% of the barcode segment and training sat at chance. The same
question is open again for RNA004, where the barcode arrives at a similar sample
offset but occupies far less signal, so being able to look at it matters more
than another summary statistic.

The SCBC data ships segment coordinates and the DRB004 release does not, so with
`--segment` the boundaries are computed instead, using ADAPTed, the adapter and
poly(A) detector that WarpDemuX is built on. That matters more here than it did
for RNA002: the window is a fresh guess on a chemistry we have never run, and an
independent detector saying where the adapter ends is a better check than our
own variance statistic agreeing with our own proposal.

ADAPTed is CC BY-NC 4.0 and is used here as a measurement tool, not
redistributed and not part of the method.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from myriaplex.io import Manifest, SignalReader  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--per-barcode", type=int, default=3)
    ap.add_argument("--samples", type=int, default=12000)
    ap.add_argument("--skip", type=int, default=1000, help="proposed window start")
    ap.add_argument("--window", type=int, default=4096, help="proposed window length")
    ap.add_argument("--sample-rate", type=int, default=0,
                    help="0 reads it from the manifest chemistry")
    ap.add_argument("--out", default="viewer_reads.json")
    ap.add_argument("--build", default="",
                    help="also write a self-contained page here")
    ap.add_argument("--segment", action="store_true",
                    help="compute adapter boundaries with ADAPTed rather than "
                         "leaving them blank")
    ap.add_argument("--spc", default="rna004_130bps@v0.2.4",
                    help="ADAPTed signal processing config")
    args = ap.parse_args()

    detect = None
    if args.segment:
        sys.path.insert(0, os.path.expanduser("~/tools/WarpDemuX"))
        from adapted.config.sig_proc import get_config
        from adapted.detect.combined import combined_detect_llr
        spc = get_config(args.spc)
        print(f"  segmenting with ADAPTed, config {args.spc}")

        def detect(sig):
            r = combined_detect_llr(np.asarray(sig, dtype=np.float32),
                                    len(sig), spc)
            if not getattr(r, "success", False):
                return None
            a, b = getattr(r, "adapter_start", None), getattr(r, "adapter_end", None)
            if a is None or b is None or b <= a:
                return None
            return int(a), int(b)

    man = Manifest.load(args.manifest)
    reader = SignalReader(man)
    names = list(man.barcodes)

    sr = args.sample_rate
    if not sr:
        chem = man.chem_code
        sr = 4000 if (len(chem) and int(np.bincount(chem).argmax()) ==
                      list(("RNA002", "RNA004", "unknown")).index("RNA004")) else 3012
    print(f"  sample rate taken as {sr} Hz")

    want = defaultdict(int)
    reads = []
    for i in range(len(man)):
        code = int(man.barcode_code[i])
        if code < 0:
            continue
        bc = names[code]
        if want[bc] >= args.per_barcode:
            continue
        try:
            # Read enough for the detector even if we display less. ADAPTed's
            # rna004 config uses a 16,000 sample working trace, so handing it
            # 12,000 asked it to find an adapter in less signal than it expects
            # and it succeeded on 1 read in 12.
            n_read = max(args.samples, 20000) if detect is not None else args.samples
            sig = reader.read(i, n_read)
        except Exception as e:
            print(f"    read {i} failed: {e}")
            continue
        if sig is None or len(sig) < args.skip + args.window:
            continue
        seg = None
        if detect is not None:
            try:
                seg = detect(sig)
            except Exception as e:
                print(f"    segmentation failed on read {i}: {e}")
        rid = man.read_id[i]
        reads.append({
            "read_id": rid.decode() if isinstance(rid, bytes) else str(rid),
            "run": list(man.runs)[int(man.run_code[i])],
            "barcode": bc,
            # The page reads both of these in updateMeta, and a missing one
            # threw before redraw() was reached, so prev and next appeared to
            # do nothing while hovering still worked.
            "sample": list(man.labs)[int(man.lab_code[i])] if len(man.labs) else "",
            "n_total": int(man.n_samples[i]),
            "sample_rate": int(sr),
            "skip": int(args.skip),
            "window": int(args.window),
            "seg_start": seg[0] if seg else -1,
            "seg_stop": seg[1] if seg else -1,
            "signal": [round(float(v), 1) for v in sig[: args.samples]],
        })
        want[bc] += 1
        if all(want[n] >= args.per_barcode for n in names if n):
            break

    print(f"  exported {len(reads)} reads: "
          + ", ".join(f"{k} {v}" for k, v in sorted(want.items())))
    if detect is not None:
        ok = [r for r in reads if r["seg_start"] >= 0]
        print(f"  adapter boundaries found for {len(ok)} of {len(reads)}")
        if ok:
            import statistics as st
            starts = [r["seg_start"] for r in ok]
            ends = [r["seg_stop"] for r in ok]
            print(f"    adapter start: median {int(st.median(starts)):,} samples")
            print(f"    adapter end:   median {int(st.median(ends)):,} samples")
            w0, w1 = args.skip, args.skip + args.window
            cov = [max(0, min(e, w1) - max(s0, w0)) / (e - s0)
                   for s0, e in zip(starts, ends) if e > s0]
            print(f"    proposed window {w0} to {w1} covers "
                  f"{st.mean(cov):.0%} of the adapter on average, "
                  f"worst read {min(cov):.0%}")
    with open(args.out, "w") as fh:
        json.dump({"reads": reads}, fh)
    print(f"  wrote {args.out}, {os.path.getsize(args.out)/1e6:.1f} MB")

    if args.build:
        tpl = open(os.path.join(ROOT, "viewer",
                                "signal_inspector_template.html")).read()
        page = tpl.replace("/*__DATA__*/", json.dumps({"reads": reads}))
        open(args.build, "w").write(page)
        print(f"  built {args.build}, {os.path.getsize(args.build)/1e6:.1f} MB, "
              f"self-contained")


if __name__ == "__main__":
    main()
