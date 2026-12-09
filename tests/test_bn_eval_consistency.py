#!/usr/bin/env python3
"""Does the embedding head collapse in eval mode once BatchNorm is trained?

The Phase 2 toy run reached 0.81 training accuracy while held-out embeddings
came out nearly identical, and the collapse traced to the BatchNorm running
statistics having seen only 27 updates. That leaves an open question: is the
head fundamentally fragile, or was it just starved?

This answers it without touching real data. Synthetic signal with a known class
structure is enough, because the question is about BatchNorm bookkeeping rather
than about barcodes. If eval-mode embeddings match train-mode ones after
thousands of updates, the head is fine and the toy result was an artefact. If
they still collapse, `proj_norm` has to go.

This is a diagnostic, not a result. Nothing here says anything about barcodes.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from myriaplex.losses import SubCenterArcFace  # noqa: E402
from myriaplex.model import build_encoder  # noqa: E402


def synthetic_batch(n_classes: int, batch: int, window: int,
                    templates: torch.Tensor, g: torch.Generator,
                    noise: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A class-dependent template buried in noise, with jitter and variable
    length, so the encoder has something learnable and the mask gets used."""
    y = torch.randint(0, n_classes, (batch,), generator=g)
    x = torch.randn(batch, window, generator=g) * noise
    mask = torch.ones(batch, window, dtype=torch.bool)
    tlen = templates.shape[1]
    for i in range(batch):
        start = int(torch.randint(0, 200, (1,), generator=g))
        x[i, start:start + tlen] += templates[y[i]]
        end = int(torch.randint(window // 2, window + 1, (1,), generator=g))
        mask[i, end:] = False
        x[i, end:] = 0.0
    return x.unsqueeze(1), mask, y


@torch.no_grad()
def spread(encoder, x, mask, mode: str) -> tuple[float, float]:
    getattr(encoder, mode)()
    e = encoder(x, mask)
    cos = (e @ e.T)[np.triu_indices(len(e), 1)]
    return float(e.std(0).mean()), float(cos.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--window", type=int, default=4000)
    ap.add_argument("--n-classes", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(args.seed)

    templates = torch.randn(args.n_classes, 400, generator=g) * 3.0
    encoder = build_encoder({}).to(device)
    head = SubCenterArcFace(encoder.embed_dim, args.n_classes).to(device)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(head.parameters()),
                            lr=3e-4, weight_decay=0.05)

    print(f"device {device}, {args.steps} steps of batch {args.batch}: "
          f"{args.steps} BatchNorm updates against the 27 the toy run gave it")

    encoder.train()
    head.train()
    for step in range(args.steps):
        x, mask, y = synthetic_batch(args.n_classes, args.batch, args.window,
                                     templates, g)
        x, mask, y = x.to(device), mask.to(device), y.to(device)
        loss, logits = head(encoder(x, mask), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(head.parameters()), 5.0)
        opt.step()
        if (step + 1) % max(1, args.steps // 5) == 0:
            acc = float((logits.argmax(1) == y).float().mean())
            print(f"  step {step + 1:5d}  loss {float(loss):.4f}  acc {acc:.3f}",
                  flush=True)

    x, mask, y = synthetic_batch(args.n_classes, 128, args.window, templates, g)
    x, mask = x.to(device), mask.to(device)
    tr_std, tr_cos = spread(encoder, x, mask, "train")
    ev_std, ev_cos = spread(encoder, x, mask, "eval")

    print("\n--- embedding spread on the same batch ---")
    print(f"  train mode (batch stats)   per-dim std {tr_std:.5f}  "
          f"mean pairwise cosine {tr_cos:+.4f}")
    print(f"  eval  mode (running stats) per-dim std {ev_std:.5f}  "
          f"mean pairwise cosine {ev_cos:+.4f}")

    # Collapse means every read points the same way: near-zero spread and a
    # mean pairwise cosine pinned at 1.
    collapsed = ev_cos > 0.95 and ev_std < 0.01
    consistent = abs(ev_cos - tr_cos) < 0.25 and ev_std > 0.2 * tr_std

    print()
    if collapsed:
        print("FAIL: eval-mode embeddings still collapse after "
              f"{args.steps} updates. This is the head, not the toy size. "
              "Drop proj_norm and go straight from the linear layer to the L2 "
              "normalisation.")
        return 1
    if not consistent:
        print("MIXED: eval mode does not collapse but does not match train "
              "mode either. Worth watching on real data.")
        return 0
    print("PASS: eval mode matches train mode once BatchNorm has enough "
          "updates. The Phase 2 toy collapse was a starved-statistics "
          "artefact, not a defect in the head.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
