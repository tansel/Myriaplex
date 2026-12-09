#!/usr/bin/env python3
"""Produce the artefact a Hailo compile actually consumes: a height-one 2D trunk.

The Dataflow Compiler takes ONNX with 2D convolution. Since a Conv1d is a
Conv2d with kernel (1, k), the conversion is a reshape of the weights and
nothing is retrained. This walks the trunk, swaps every Conv1d and BatchNorm1d
for its 2D counterpart, copies the weights across, checks the converted model
gives the same answer as the original, and exports.

Verification is the point. A converted graph that compiles but computes
something else is worse than one that fails to compile, so this refuses to
write the file if the outputs disagree.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from myriaplex.model import build_encoder  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def to_2d(module: nn.Module) -> nn.Module:
    """Replace every 1D layer in place with the height-one 2D equivalent."""
    for name, child in module.named_children():
        if isinstance(child, nn.Conv1d):
            k = child.kernel_size[0]
            new = nn.Conv2d(
                child.in_channels, child.out_channels, (1, k),
                stride=(1, child.stride[0]), padding=(0, child.padding[0]),
                dilation=(1, child.dilation[0]), groups=child.groups,
                bias=child.bias is not None,
            )
            new.weight.data = child.weight.data.unsqueeze(2).clone()
            if child.bias is not None:
                new.bias.data = child.bias.data.clone()
            setattr(module, name, new)
        elif isinstance(child, nn.BatchNorm1d):
            new = nn.BatchNorm2d(child.num_features, eps=child.eps,
                                 momentum=child.momentum, affine=child.affine,
                                 track_running_stats=child.track_running_stats)
            new.load_state_dict(child.state_dict())
            setattr(module, name, new)
        else:
            to_2d(child)
    return module


class Trunk1D(nn.Module):
    def __init__(self, e):
        super().__init__()
        self.stem, self.trunk, self.norm = e.stem, e.trunk, e.trunk_norm

    def forward(self, x):
        return F.gelu(self.norm(self.trunk(self.stem(x))))


class Trunk2D(nn.Module):
    """Same trunk, height-one 2D. Input and output stay (B, C, L)."""

    def __init__(self, t1d: Trunk1D):
        super().__init__()
        self.inner = to_2d(t1d)

    def forward(self, x):
        return self.inner(x.unsqueeze(2)).squeeze(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--checkpoint", default=None,
                    help="trained weights; without one the graph shape is still "
                         "exact but the numbers are random init")
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts", "trunk_2d.onnx"))
    args = ap.parse_args()

    torch.manual_seed(0)
    enc = build_encoder({"max_dilation": 32}).eval()
    if args.checkpoint:
        sd = torch.load(args.checkpoint, map_location="cpu")
        sd = sd.get("model", sd)
        missing, unexpected = enc.load_state_dict(sd, strict=False)
        print(f"loaded {args.checkpoint}: {len(missing)} missing, "
              f"{len(unexpected)} unexpected keys")

    import copy
    t1 = Trunk1D(copy.deepcopy(enc)).eval()
    t2 = Trunk2D(Trunk1D(copy.deepcopy(enc))).eval()

    x = torch.randn(2, 1, args.window)
    with torch.no_grad():
        y1, y2 = t1(x), t2(x)
    diff = float((y1 - y2).abs().max())
    print(f"output shape {tuple(y1.shape)}, max abs difference {diff:.3e}")
    if diff > 1e-4:
        sys.exit(f"conversion changed the computation by {diff:.3e}, refusing to export")
    print("  conversion verified")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.onnx.export(t2, (x[:1],), args.out, opset_version=11,
                      input_names=["signal"], output_names=["features"],
                      dynamo=False)
    print(f"exported {args.out}, {os.path.getsize(args.out)/1e6:.1f} MB, opset 11")

    rec = {"experiment": "export_trunk_hailo",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "window": args.window, "checkpoint": args.checkpoint,
           "max_abs_diff_vs_1d": diff, "onnx": args.out}

    try:
        import onnx
        m = onnx.load(args.out)
        onnx.checker.check_model(m)
        ops = Counter(n.op_type for n in m.graph.node)
        dil = Counter()
        for n in m.graph.node:
            if n.op_type == "Conv":
                a = {v.name: list(v.ints) for v in n.attribute if v.ints}
                dil[tuple(a.get("dilations", [1, 1]))] += 1
        print(f"  {sum(ops.values())} nodes: " +
              ", ".join(f"{k} x{v}" for k, v in ops.most_common()))
        print("  Conv dilations (height, width):")
        for d, n in sorted(dil.items()):
            print(f"    {str(d):>10} x{n}")
        rec["operators"] = dict(ops)
        rec["dilations"] = {str(k): v for k, v in dil.items()}
        rec["max_width_dilation"] = max(d[-1] for d in dil)
    except ImportError:
        print("  onnx not installed, skipping graph inspection")

    dst = os.path.join(ROOT, "results", "export_trunk_hailo.json")
    json.dump(rec, open(dst, "w"), indent=2)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
