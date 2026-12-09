"""Turning a raw current trace into the tensor the encoder sees.

Dwell is preserved. Nothing here resamples to a fixed number of samples: a
short read is padded and masked instead, so the model can tell padding from
signal. The resampling arm in Phase 6 is a deliberate ablation and lives behind
`resample=True`, off by default.
"""

from __future__ import annotations

import numpy as np

# 1.4826 * MAD estimates the standard deviation of a normal distribution, so
# the scaled signal is comparable to a z-score without being thrown by the
# outliers that adapter and stall regions produce.
MAD_TO_SIGMA = 1.4826


def normalise(signal: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Median centring and MAD scaling, computed per read over the window."""
    if signal.size == 0:
        return signal.astype(np.float32)
    med = np.median(signal)
    mad = np.median(np.abs(signal - med))
    scale = MAD_TO_SIGMA * mad
    if scale < eps:
        scale = float(np.std(signal)) or 1.0
    return ((signal - med) / scale).astype(np.float32)


def trim_start(signal: np.ndarray, skip: int) -> np.ndarray:
    """Drop the first `skip` samples. The very start of an RNA read is often
    an open-pore or stall artefact rather than adapter."""
    return signal[skip:] if skip else signal


def pad_and_mask(signal: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit to `window` samples. Returns the signal and a mask that is True on
    real samples and False on padding."""
    n = min(signal.shape[0], window)
    out = np.zeros(window, dtype=np.float32)
    mask = np.zeros(window, dtype=bool)
    out[:n] = signal[:n]
    mask[:n] = True
    return out, mask


def resample_linear(signal: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Ablation arm only. Destroys dwell, which is why it is not the default."""
    if signal.size == 0:
        return np.zeros(window, dtype=np.float32), np.zeros(window, dtype=bool)
    src = np.linspace(0.0, 1.0, num=signal.shape[0], dtype=np.float64)
    dst = np.linspace(0.0, 1.0, num=window, dtype=np.float64)
    return (np.interp(dst, src, signal).astype(np.float32),
            np.ones(window, dtype=bool))


def prepare(signal: np.ndarray, window: int = 4000, skip: int = 0,
            resample: bool = False,
            ref: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The default path: trim, fit to the window, then normalise.

    Normalising after windowing is deliberate. The statistics come from the
    span the encoder actually sees, so a long read and a short one are scaled
    on the same basis.
    """
    sig = trim_start(signal, skip)
    if resample:
        sig, mask = resample_linear(sig, window)
    else:
        sig, mask = pad_and_mask(sig, window)
    if mask.any():
        if ref is not None and np.size(ref):
            # Statistics from a fixed reference region instead of the window.
            # Normalising by the window's own median and MAD is signal
            # dependent: when the window is mostly barcode, those statistics
            # carry the barcode and dividing by them cancels part of it.
            # Measured on DRB004, the between-barcode spread of the window
            # median falls from 0.59 of the within-barcode spread at a 2,048
            # window to 0.09 at 16,384, and equal error rate tracks it.
            med = float(np.median(ref))
            mad = float(np.median(np.abs(ref - med)))
            scale = MAD_TO_SIGMA * mad
            if scale < 1e-6:
                scale = float(np.std(ref)) or 1.0
            sig[mask] = ((sig[mask] - med) / scale).astype(np.float32)
        else:
            sig[mask] = normalise(sig[mask])
    return sig, mask


def time_warp(signal: np.ndarray, rng: np.random.Generator,
              sigma: float = 0.3, dwell_mean: float = 31.0,
              n_knots: int | None = None) -> np.ndarray:
    """Locally stretch and compress the signal, leaving its length alone.

    A monotonic warp is built from smoothly varying random rates, so one
    stretch of the read is read faster and another slower. That is what dwell
    variation does: the pore holds some bases longer than others, and the
    encoder currently has no reason to expect it, having only ever seen signal
    with zero dwell deviation.

    One knot per base by default, because dwell varies per base and a coarser
    warp would impose long smooth drifts instead, which is a different and
    easier distortion. `sigma` is the log-normal spread of the per-base rate,
    so it is the coefficient of variation of dwell: at RNA004's mean dwell of
    31 samples per base, sigma 0.5 is a dwell deviation near 16.
    """
    n = signal.shape[0]
    if n < 4 or sigma <= 0:
        return signal
    if n_knots is None:
        n_knots = max(4, int(n / max(dwell_mean, 1.0)))
    knots = rng.normal(0.0, sigma, n_knots + 1)
    rates = np.exp(np.interp(np.arange(n),
                             np.linspace(0, n - 1, n_knots + 1), knots))
    w = np.cumsum(rates)
    w = (w - w[0]) / max(w[-1] - w[0], 1e-9) * (n - 1)
    return np.interp(w, np.arange(n), signal).astype(np.float32)


def augment(signal: np.ndarray, rng: np.random.Generator,
            dwell_sigma: float = 0.0, amp_noise: float = 0.0,
            amp_scale: float = 0.0, baseline_shift: float = 0.0,
            dwell_mean: float = 31.0,
            amp_noise_per_read: bool = False) -> np.ndarray:
    """Apply signal-space augmentation. Training only, never at evaluation.

    `dwell_sigma` is drawn per read from zero up to the configured value, so
    the encoder sees clean reads alongside badly warped ones rather than being
    trained on one fixed amount of distortion.
    """
    out = signal
    if dwell_sigma > 0:
        out = time_warp(out, rng, sigma=float(rng.uniform(0.0, dwell_sigma)),
                        dwell_mean=dwell_mean)
    if amp_scale > 0:
        out = out * float(np.exp(rng.normal(0.0, amp_scale)))
    if baseline_shift > 0:
        out = out + float(rng.normal(0.0, baseline_shift)) * (out.std() or 1.0)
    if amp_noise > 0:
        # Real reads differ in signal quality far more than simulated ones do:
        # the read-to-read spread of per-sample roughness is 0.157 in DRB004
        # against 0.027 in simulation, a six-fold difference. A single fixed
        # noise level cannot produce that, because every read gets the same
        # amount. Drawing the level per read does, and follows what dwell_sigma
        # already does above. Off by default so existing configs are unchanged.
        level = float(rng.uniform(0.0, amp_noise)) if amp_noise_per_read else amp_noise
        if level > 0:
            out = out + rng.normal(0.0, level * (out.std() or 1.0),
                                   size=out.shape).astype(np.float32)
    return out.astype(np.float32)
