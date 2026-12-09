#!/usr/bin/env python3
"""Is a Conv1d the same thing as a Conv2d with height one, and does it cost more?

Accelerator toolchains are built for 2D vision, so a 1D convolution has to be
expressed as 2D to reach them. There are two ways to do that and they are not
equally sensible.

  height 1   treat (C, L) as (C, 1, L) and use kernels of shape (1, k). The
             arithmetic is identical, so weights transfer and outputs match to
             floating point noise.

  height 3   pad the signal with a zero row above and below and use (3, k)
             kernels. Two thirds of every kernel then multiplies zeros. The
             output is the same, the cost is not.

This measures both, on outputs and on time, rather than arguing from first
principles.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    torch.manual_seed(0)
    C_IN, C_OUT, K, L, B = 128, 256, 5, 1024, 8

    c1 = nn.Conv1d(C_IN, C_OUT, K, padding=K // 2, bias=False).eval()

    # Height one: the same weights, reshaped. Nothing is learned differently.
    c2 = nn.Conv2d(C_IN, C_OUT, (1, K), padding=(0, K // 2), bias=False).eval()
    c2.weight.data = c1.weight.data.unsqueeze(2).clone()

    # Height three with zero rows: kernel spans all three rows, so two thirds
    # of its weights only ever see padding.
    c3 = nn.Conv2d(C_IN, C_OUT, (3, K), padding=(0, K // 2), bias=False).eval()
    c3.weight.data.zero_()
    c3.weight.data[:, :, 1, :] = c1.weight.data

    x1 = torch.randn(B, C_IN, L)
    x2 = x1.unsqueeze(2)
    x3 = torch.zeros(B, C_IN, 3, L)
    x3[:, :, 1, :] = x1

    with torch.no_grad():
        y1 = c1(x1)
        y2 = c2(x2).squeeze(2)
        y3 = c3(x3).squeeze(2)

    d2 = float((y1 - y2).abs().max())
    d3 = float((y1 - y3).abs().max())
    print(f"output shapes: 1d {tuple(y1.shape)}, h1 {tuple(y2.shape)}, h3 {tuple(y3.shape)}")
    print(f"max abs difference against Conv1d:")
    print(f"  height 1: {d2:.3e}   {'identical' if d2 < 1e-4 else 'DIFFERENT'}")
    print(f"  height 3: {d3:.3e}   {'identical' if d3 < 1e-4 else 'DIFFERENT'}")

    def timeit(fn, x, n=30):
        with torch.no_grad():
            fn(x)
            t = time.perf_counter()
            for _ in range(n):
                fn(x)
            return (time.perf_counter() - t) / n * 1000

    t1, t2, t3 = timeit(c1, x1), timeit(c2, x2), timeit(c3, x3)
    print(f"\ntime per call, CPU, batch {B}:")
    print(f"  Conv1d              {t1:7.2f} ms")
    print(f"  Conv2d height 1     {t2:7.2f} ms   {t2/t1:.2f}x")
    print(f"  Conv2d height 3     {t3:7.2f} ms   {t3/t1:.2f}x")

    w1 = c1.weight.numel()
    print(f"\nweights per layer:")
    print(f"  Conv1d and height 1 {w1:>10,}")
    print(f"  height 3            {c3.weight.numel():>10,}  "
          f"of which {int((c3.weight == 0).sum()):,} are structurally zero")

    rec = {
        "experiment": "conv2d_equivalence",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "max_diff_height1": d2, "max_diff_height3": d3,
        "ms_conv1d": round(t1, 3), "ms_height1": round(t2, 3),
        "ms_height3": round(t3, 3),
        "weights_conv1d": w1, "weights_height3": c3.weight.numel(),
        "conclusion": ("Height one is arithmetically identical to Conv1d and "
                       "weights transfer directly. Height three computes the "
                       "same answer while spending most of its multiplies on "
                       "zeros."),
    }
    dst = os.path.join(ROOT, "results", "conv2d_equivalence.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(rec, open(dst, "w"), indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
