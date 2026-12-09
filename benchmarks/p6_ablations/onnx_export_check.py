#!/usr/bin/env python3
"""Will the encoder export to ONNX, and which operators does it need?

Every accelerator path starts here. Hailo, Coral and the rest compile from ONNX
or TFLite and each supports a restricted operator set aimed at 2D vision, so
the useful question is not "is it fast enough" but "does the graph compile at
all".

Reports the operator inventory and flags the ones that commonly fail on NPU
toolchains, so the answer is specific rather than a guess.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.model import build_encoder  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Operators that NPU compilers frequently reject or fall back to CPU for.
# Conv, BatchNorm and Relu are universally supported and not listed.
AWKWARD = {
    "ReduceMean": "time-axis reduction, often CPU fallback",
    "ReduceSum": "time-axis reduction, often CPU fallback",
    "Softmax": "supported on some, but not along a long time axis",
    "Sqrt": "elementwise, usually fine, but appears in the std and L2 paths",
    "Erf": "GELU expands to this; many NPUs want ReLU instead",
    "Gelu": "often unsupported directly",
    "Where": "masking, dynamic control, commonly unsupported",
    "Expand": "broadcast, sometimes unsupported",
    "LpNormalization": "L2 normalise, frequently unsupported",
    "Div": "fine elementwise, but the L2 divide needs dynamic range",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--strided", action="store_true",
                    help="export the strided trunk variant instead")
    ap.add_argument("--trunk-only", action="store_true",
                    help="export without the pooling head, the split a device "
                         "with a restricted operator set would need")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "onnx_export_check.json"))
    args = ap.parse_args()

    cfg = {"max_dilation": 32}
    if args.strided:
        cfg["stage_strides"] = (1, 2, 2)
    enc = build_encoder(cfg).eval()

    if args.trunk_only:
        class TrunkOnly(torch.nn.Module):
            def __init__(self, e):
                super().__init__()
                self.stem, self.trunk, self.norm = e.stem, e.trunk, e.trunk_norm

            def forward(self, x):
                return torch.nn.functional.gelu(self.norm(self.trunk(self.stem(x))))
        model, inputs = TrunkOnly(enc), (torch.randn(1, 1, args.window),)
    else:
        class Full(torch.nn.Module):
            def __init__(self, e):
                super().__init__()
                self.e = e

            def forward(self, x):
                return self.e(x, None)
        model, inputs = Full(enc), (torch.randn(1, 1, args.window),)

    path = os.path.join("/tmp", "encoder.onnx")
    print(f"exporting {'trunk only' if args.trunk_only else 'full encoder'}, "
          f"window {args.window}{', strided' if args.strided else ''}")
    try:
        torch.onnx.export(model, inputs, path, opset_version=17,
                          input_names=["signal"], output_names=["embedding"],
                          dynamo=False)
    except Exception as e:
        print(f"  EXPORT FAILED: {type(e).__name__}: {str(e)[:200]}")
        json.dump({"exported": False, "error": str(e)[:500]}, open(args.out, "w"))
        return 1

    size = os.path.getsize(path)
    print(f"  exported, {size/1e6:.1f} MB")

    try:
        import onnx
        m = onnx.load(path)
        onnx.checker.check_model(m)
        ops = Counter(n.op_type for n in m.graph.node)
        print(f"  graph valid, {sum(ops.values())} nodes, {len(ops)} distinct ops")
    except ImportError:
        print("  onnx package not installed, cannot inspect operators")
        json.dump({"exported": True, "size_bytes": size,
                   "note": "install onnx to inspect operators"}, open(args.out, "w"))
        return 0

    print("\n  operator inventory:")
    for op, n in ops.most_common():
        flag = AWKWARD.get(op)
        mark = f"   <-- {flag}" if flag else ""
        print(f"    {op:<22} {n:>4}{mark}")

    problems = {op: AWKWARD[op] for op in ops if op in AWKWARD}
    print(f"\n  operators likely to need CPU fallback or a rewrite: "
          f"{len(problems)}")

    json.dump({
        "experiment": "onnx_export_check",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "trunk_only": args.trunk_only, "strided": args.strided,
        "window": args.window, "exported": True, "size_bytes": size,
        "n_nodes": sum(ops.values()),
        "operators": dict(ops), "awkward_operators": problems,
    }, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
