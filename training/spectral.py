"""Optional multi-resolution magnitude loss for the 40 kHz generator."""
from functools import lru_cache
from math import sqrt

import torch
from torch.nn import functional as F


# 12.8, 25.6 and 102.4 ms. The standard mel term already uses 51.2 ms.
FFT_SIZES = (512, 1024, 4096)
FLOOR = 1e-3


@lru_cache(maxsize=12)
def _window(size, device):
    # A window first used during validation must remain usable for backward.
    with torch.inference_mode(False):
        return torch.hann_window(size, dtype=torch.float32, device=device)


def _mono(y):
    if y.ndim == 3 and y.size(1) == 1:
        y = y[:, 0]
    if y.ndim != 2 or not y.size(0) or y.size(1) <= max(FFT_SIZES) // 2:
        raise ValueError("Expected nonempty mono B×T or B×1×T audio, T > 2048")
    return y.float()


def multiresolution_loss(fake, real):
    """Mean log-magnitude error plus bounded spectral convergence, before weighting.

    Average over examples independently so a loud singer cannot dominate the
    batch. Normalizing each STFT makes the soft magnitude floor comparable.
    A symmetric norm denominator keeps quiet reference windows well-conditioned.
    """
    fake, real = _mono(fake), _mono(real.detach())
    if fake.shape != real.shape or fake.device != real.device:
        raise ValueError("Generated and target audio must have matching shapes and devices")
    terms = []
    for size in FFT_SIZES:
        def magnitude(y):
            return torch.stft(y, n_fft=size, hop_length=size // 4,
                              window=_window(size, y.device), center=True,
                              normalized=True, return_complex=True).abs().flatten(1)

        pred, target = magnitude(fake), magnitude(real)
        scale = pred.norm(dim=1) + target.norm(dim=1) + FLOOR * sqrt(target.size(1))
        convergence = (pred - target).norm(dim=1) / scale
        log_error = F.l1_loss(torch.log(pred + FLOOR), torch.log(target + FLOOR))
        terms.append(convergence.mean() + log_error)
    return torch.stack(terms).mean()
