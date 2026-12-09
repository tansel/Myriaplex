"""The 1D convolutional encoder.

Raw current in, one L2 normalised embedding out. No 2D detector and no image
representation: the GAF arm exists only as an ablation in Phase 6 and gets
dropped from the method if this matches it at equal compute.

Three things drive the design. Dwell is preserved, so the network has to accept
variable length and a padding mask rather than a resampled fixed grid. The
receptive field has to cover the whole window, which dilation buys far more
cheaply than depth. And the whole thing has to fit on the A4000 next to a
reference index, because the memory argument is part of the paper.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def downsample_mask(mask: torch.Tensor, factor: int) -> torch.Tensor:
    """Shrink a sample level mask to match a strided feature map.

    A frame counts as real if any sample inside it was real. Being generous at
    the boundary is the right way round: treating a real frame as padding would
    throw away signal, and at most one frame per read is affected.
    """
    b, t = mask.shape
    pad = (-t) % factor
    if pad:
        mask = F.pad(mask, (0, pad), value=False)
    return mask.view(b, -1, factor).any(dim=2)


class ResBlock(nn.Module):
    """Pre-activation residual block with a dilated convolution."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1,
                 dropout: float = 0.0):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.norm1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad,
                               dilation=dilation, bias=False)
        self.norm2 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad,
                               dilation=dilation, bias=False)
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.drop(h)
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class Transition(nn.Module):
    """Widen the channel count between trunk stages, optionally downsampling."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.norm = nn.BatchNorm1d(c_in)
        k = 1 if stride == 1 else 2 * stride
        self.conv = nn.Conv1d(c_in, c_out, k, stride=stride,
                              padding=(k - stride) // 2, bias=False)
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.gelu(self.norm(x)))


class Stem(nn.Module):
    """Strided convolutions taking the sample rate down by 8.

    The first kernel is wide on purpose. At 4 kHz a single translocation event
    spans tens of samples, so a narrow first kernel sees less than one event.
    """

    def __init__(self, channels: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, channels // 2, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(channels // 2), nn.GELU(),
            nn.Conv1d(channels // 2, channels, 9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(channels), nn.GELU(),
            nn.Conv1d(channels, channels, 9, stride=2, padding=4, bias=False),
        )
        self.factor = 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentiveStatsPool(nn.Module):
    """Attentive statistics pooling to a fixed length vector.

    The standard choice in speaker verification, and it fits here for the same
    reason: variable length in, one vector out, and the attention can ignore
    the parts of the window that carry no barcode. Padding is masked out of
    both the attention and the statistics, so a padded batch gives the same
    answer as an unpadded one.
    """

    def __init__(self, channels: int, bottleneck: int = 128):
        super().__init__()
        # Attention sees the frame alongside the utterance level context, so
        # it can judge a frame relative to the read it came from.
        self.attn = nn.Sequential(
            nn.Conv1d(channels * 3, bottleneck, 1),
            nn.BatchNorm1d(bottleneck), nn.Tanh(),
            nn.Conv1d(bottleneck, channels, 1),
        )
        self.out_dim = channels * 2

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            mask = torch.ones(x.shape[0], x.shape[2], dtype=torch.bool,
                              device=x.device)
        m = mask.unsqueeze(1).to(x.dtype)
        n = m.sum(dim=2, keepdim=True).clamp(min=1.0)

        mean = (x * m).sum(dim=2, keepdim=True) / n
        var = ((x - mean).pow(2) * m).sum(dim=2, keepdim=True) / n
        std = var.clamp(min=1e-8).sqrt()

        ctx = torch.cat([x, mean.expand_as(x), std.expand_as(x)], dim=1)
        logits = self.attn(ctx)
        logits = logits.masked_fill(~mask.unsqueeze(1), float("-inf"))
        w = torch.softmax(logits, dim=2)

        wmean = (x * w).sum(dim=2)
        wvar = ((x - wmean.unsqueeze(2)).pow(2) * w).sum(dim=2)
        return torch.cat([wmean, wvar.clamp(min=1e-8).sqrt()], dim=1)


class SignalEncoder(nn.Module):
    """Raw signal to an L2 normalised embedding.

    `embed_dim` 192 to start, 256 as the fallback if 192 underfits at large
    vocabularies. Both are config, not code.
    """

    def __init__(self, embed_dim: int = 192, boundary_head: bool = False,
                 stem_channels: int = 128,
                 stage_channels: tuple[int, ...] = (128, 256, 512),
                 blocks_per_stage: int = 3, kernel_size: int = 5,
                 dilation_base: int = 2, max_dilation: int = 16,
                 stage_strides: tuple[int, ...] = (1, 1, 1),
                 dropout: float = 0.0, pool_bottleneck: int = 128):
        super().__init__()
        self.stem = Stem(stem_channels)
        self.downsample_factor = self.stem.factor

        layers: list[nn.Module] = []
        c_prev = stem_channels
        block_index = 0
        total_stride = 1
        for si, c in enumerate(stage_channels):
            stride = (stage_strides[si] if si < len(stage_strides) else 1)
            if c != c_prev or stride > 1:
                # Striding here rather than inside the blocks keeps the residual
                # paths shape-preserving. Halving the frame count as channels
                # widen is what stops the wide stages costing four times what
                # the narrow ones do for the same depth.
                layers.append(Transition(c_prev, c, stride=stride))
                c_prev = c
                total_stride *= stride
            for _ in range(blocks_per_stage):
                # Dilation grows across the whole trunk, not per stage. Resetting
                # it at every stage boundary caps the receptive field well below
                # the window, which leaves the trunk unable to see a whole
                # barcode at once. Capped so the largest dilation stays small
                # against the feature map and does not degenerate into sampling
                # a sparse grid.
                d = min(dilation_base ** block_index, max_dilation)
                layers.append(ResBlock(c, kernel_size, d, dropout))
                block_index += 1
        self.trunk = nn.Sequential(*layers)
        self.trunk_stride = total_stride
        self.trunk_norm = nn.BatchNorm1d(c_prev)

        self.pool = AttentiveStatsPool(c_prev, pool_bottleneck)
        self.proj = nn.Linear(self.pool.out_dim, embed_dim)
        self.proj_norm = nn.BatchNorm1d(embed_dim)
        self.embed_dim = embed_dim
        # Two scalars predicting where the adapter and barcode region starts and
        # ends, in units of the input window. Supervised by Dorado's own tags,
        # never by our segmenter, so the head cannot inherit the segmenter's
        # errors. Off by default: it only exists to ask whether the encoder
        # knows where the barcode is.
        self.boundary = None
        if boundary_head:
            self.boundary = nn.Sequential(
                nn.Linear(embed_dim, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, signal: torch.Tensor, mask: torch.Tensor | None = None,
                normalise: bool = True, with_boundaries: bool = False):
        if signal.dim() == 2:
            signal = signal.unsqueeze(1)
        x = self.stem(signal)
        x = self.trunk(x)
        x = F.gelu(self.trunk_norm(x))

        m = None
        if mask is not None:
            m = downsample_mask(mask, self.downsample_factor * self.trunk_stride)
            # Guard against a stem length that does not divide exactly.
            if m.shape[1] != x.shape[2]:
                m = m[:, :x.shape[2]] if m.shape[1] > x.shape[2] else F.pad(
                    m, (0, x.shape[2] - m.shape[1]), value=False)

        e = self.proj(self.pool(x, m))
        e = self.proj_norm(e)
        out = F.normalize(e, p=2, dim=1) if normalise else e
        if with_boundaries:
            if self.boundary is None:
                raise ValueError("this encoder was built without a boundary head")
            return out, self.boundary(e)
        return out

    def receptive_field(self) -> int:
        """Samples of input that influence one output frame. Should cover the
        window, otherwise the trunk cannot see a whole barcode at once."""
        rf, stride = 1, 1
        for k, s in ((15, 2), (9, 2), (9, 2)):
            rf += (k - 1) * stride
            stride *= s
        for layer in self.trunk:
            if isinstance(layer, Transition):
                # Counted for two reasons. Its own kernel widens the field, and
                # when it strides, every layer above it reaches further in input
                # samples. Skipping it made every strided variant report the
                # unstrided number.
                k = layer.conv.kernel_size[0]
                rf += (k - 1) * stride
                stride *= layer.stride
            elif isinstance(layer, ResBlock):
                for conv in (layer.conv1, layer.conv2):
                    k = conv.kernel_size[0]
                    d = conv.dilation[0]
                    rf += (k - 1) * d * stride
        return rf

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_encoder(cfg: dict) -> SignalEncoder:
    """Build from a config dict, so an experiment is reproducible from its
    record alone."""
    return SignalEncoder(
        embed_dim=cfg.get("embed_dim", 192),
        boundary_head=cfg.get("boundary_head", False),
        stem_channels=cfg.get("stem_channels", 128),
        stage_channels=tuple(cfg.get("stage_channels", (128, 256, 512))),
        blocks_per_stage=cfg.get("blocks_per_stage", 3),
        kernel_size=cfg.get("kernel_size", 5),
        dilation_base=cfg.get("dilation_base", 2),
        max_dilation=cfg.get("max_dilation", 16),
        stage_strides=tuple(cfg.get("stage_strides", (1, 1, 1))),
        dropout=cfg.get("dropout", 0.0),
        pool_bottleneck=cfg.get("pool_bottleneck", 128),
    )


def config_from_checkpoint(ck: dict) -> dict:
    """Pull the model config out of a checkpoint, whatever it was called.

    Checkpoints in this project carry it under `model_cfg`. Earlier and later
    code has looked for `model_config` and `config.model`, and guessing wrong
    fails with an AttributeError on None several frames away from the cause,
    which is what happened to both the CLI and the splice experiment.
    """
    for key in ("model_cfg", "model_config"):
        if isinstance(ck.get(key), dict):
            return ck[key]
    cfg = ck.get("config")
    if isinstance(cfg, dict) and isinstance(cfg.get("model"), dict):
        return cfg["model"]
    raise KeyError(
        "no model config in this checkpoint; looked for model_cfg, "
        f"model_config and config.model, found keys {sorted(ck.keys())}")


def encoder_state_from_checkpoint(ck: dict):
    for key in ("encoder", "encoder_state", "state_dict"):
        if isinstance(ck.get(key), dict):
            return ck[key]
    raise KeyError(f"no encoder weights in this checkpoint; found {sorted(ck.keys())}")
