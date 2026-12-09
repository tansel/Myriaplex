"""Training objectives.

Sub-centre ArcFace is the method's loss. A plain softmax head sits alongside it
sharing the same encoder, because that is the Phase 5 baseline arm and an
undertrained baseline is the easiest thing for a reviewer to attack.

Sub-centres are here because a barcode class holds real signal heterogeneity
from pore to pore and flow cell to flow cell, and forcing that into one
centroid hurts. If they turn out not to help, that gets reported: a negative
result on sub-centres is still a result for the methods section.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFace(nn.Module):
    """Sub-centre ArcFace.

    Each class owns `n_subcenters` centroids. A read is scored against the
    closest one, so a class can be multi-modal without the loss fighting it.
    With `n_subcenters=1` this is ordinary ArcFace, which is what the ablation
    compares against.
    """

    def __init__(self, embed_dim: int, n_classes: int, n_subcenters: int = 3,
                 scale: float = 30.0, margin: float = 0.2,
                 easy_margin: bool = False):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_classes = n_classes
        self.n_subcenters = n_subcenters
        self.scale = scale
        self.margin = margin
        self.easy_margin = easy_margin

        self.weight = nn.Parameter(
            torch.empty(n_classes * n_subcenters, embed_dim))
        nn.init.xavier_uniform_(self.weight)

        self.register_buffer("_cos_m", torch.tensor(math.cos(margin)))
        self.register_buffer("_sin_m", torch.tensor(math.sin(margin)))
        # Past this point cos(theta + m) starts increasing again, which would
        # reward a worse angle. Beyond it, fall back to a linear penalty.
        self.register_buffer("_threshold", torch.tensor(math.cos(math.pi - margin)))
        self.register_buffer("_mm", torch.tensor(math.sin(math.pi - margin) * margin))

    def cosine(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Cosine to the nearest sub-centre of every class."""
        w = F.normalize(self.weight, p=2, dim=1)
        cos = F.linear(F.normalize(embeddings, p=2, dim=1), w)
        if self.n_subcenters > 1:
            cos = cos.view(-1, self.n_classes, self.n_subcenters).amax(dim=2)
        return cos

    def forward(self, embeddings: torch.Tensor,
                labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the loss and the plain cosine logits.

        The cosine logits come back unmargined so that accuracy during training
        is measured the same way it will be at inference.
        """
        cos = self.cosine(embeddings)
        # float32 for the angle maths: in half precision the acos region near
        # +/-1 loses enough precision to make the margin jitter.
        cos_f = cos.float().clamp(-1 + 1e-7, 1 - 1e-7)
        sin = torch.sqrt((1.0 - cos_f.pow(2)).clamp(min=1e-9))
        cos_with_margin = cos_f * self._cos_m - sin * self._sin_m

        if self.easy_margin:
            cos_with_margin = torch.where(cos_f > 0, cos_with_margin, cos_f)
        else:
            cos_with_margin = torch.where(cos_f > self._threshold,
                                          cos_with_margin, cos_f - self._mm)

        onehot = F.one_hot(labels, self.n_classes).to(cos_f.dtype)
        logits = self.scale * (onehot * cos_with_margin + (1 - onehot) * cos_f)
        return F.cross_entropy(logits, labels), cos

    def extra_repr(self) -> str:
        return (f"embed_dim={self.embed_dim}, n_classes={self.n_classes}, "
                f"n_subcenters={self.n_subcenters}, scale={self.scale}, "
                f"margin={self.margin}")


class SoftmaxHead(nn.Module):
    """The Phase 5 baseline arm: an ordinary linear classifier.

    This is the design the paper argues against, so it gets every advantage:
    the same encoder, the same training budget, and a bias term. Its final
    layer grows with the vocabulary, which is the cost being measured.
    """

    def __init__(self, embed_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(embed_dim, n_classes)
        self.n_classes = n_classes

    def forward(self, embeddings: torch.Tensor,
                labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.fc(embeddings)
        return F.cross_entropy(logits, labels), logits

    def n_head_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_head(cfg: dict, embed_dim: int, n_classes: int) -> nn.Module:
    kind = cfg.get("loss", "subcenter_arcface")
    if kind == "subcenter_arcface":
        return SubCenterArcFace(
            embed_dim, n_classes,
            n_subcenters=cfg.get("n_subcenters", 3),
            scale=cfg.get("scale", 30.0),
            margin=cfg.get("margin", 0.2),
            easy_margin=cfg.get("easy_margin", False),
        )
    if kind == "softmax":
        return SoftmaxHead(embed_dim, n_classes)
    raise ValueError(f"unknown loss {kind!r}, expected subcenter_arcface or softmax")


# --------------------------------------------------------------------------
# Verification metrics
# --------------------------------------------------------------------------

def equal_error_rate(scores: torch.Tensor,
                     is_same: torch.Tensor) -> tuple[float, float]:
    """Equal error rate over verification pairs, plus the threshold at it.

    This is the Phase 2 acceptance metric. It asks whether the embedding space
    separates barcodes at all, without involving an index or a threshold
    choice, so a failure here is a failure of the representation itself.
    """
    scores = scores.detach().float().flatten()
    is_same = is_same.detach().bool().flatten()
    if is_same.all() or (~is_same).any() is False:
        raise ValueError("need both matching and non-matching pairs for an EER")

    order = torch.argsort(scores, descending=True)
    labels = is_same[order]
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need both matching and non-matching pairs for an EER")

    # Sweeping the threshold down the sorted scores: everything above it is
    # accepted, so false negatives fall and false positives rise.
    tp = torch.cumsum(labels.float(), dim=0)
    fp = torch.cumsum((~labels).float(), dim=0)
    fnr = 1.0 - tp / n_pos
    fpr = fp / n_neg

    i = int(torch.argmin((fnr - fpr).abs()))
    eer = float((fnr[i] + fpr[i]) / 2)
    return eer, float(scores[order][i])


class PrototypicalLoss(nn.Module):
    """Episodic prototypical loss.

    Each episode draws N barcodes, splits their reads into a support set and a
    query set, averages the support embeddings into prototypes, and classifies
    the queries by distance to those prototypes.

    The point is that this is the operation used at enrolment. Sub-centre
    ArcFace trains a fixed weight per class and then throws it away at
    inference, so nothing ever asks the encoder to place a class it has not
    seen. Here the classes change every episode and the prototypes are built
    from data, so the only way to lower the loss is to produce a space where an
    unfamiliar barcode's mean lands near its own reads.

    Cosine rather than squared euclidean, to match how the index scores.
    """

    def __init__(self, scale: float = 10.0, metric: str = "cosine"):
        super().__init__()
        self.scale = scale
        self.metric = metric

    def forward(self, support: torch.Tensor, support_y: torch.Tensor,
                query: torch.Tensor, query_y: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        classes = torch.unique(support_y)
        protos = []
        for c in classes:
            members = support[support_y == c]
            protos.append(F.normalize(F.normalize(members, dim=1).mean(0), dim=0))
        protos = torch.stack(protos)

        if self.metric == "cosine":
            logits = self.scale * (F.normalize(query, dim=1) @ protos.T)
        else:
            logits = -torch.cdist(query, protos).pow(2)

        # Episode-local targets: class 3 of this episode, not barcode 3.
        remap = {int(c): i for i, c in enumerate(classes.tolist())}
        target = torch.tensor([remap[int(v)] for v in query_y.tolist()],
                              device=query.device)
        return F.cross_entropy(logits, target), logits
