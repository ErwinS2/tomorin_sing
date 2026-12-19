"""Optional gentle lift for the 16 kHz HuBERT guide after voice.analyze."""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .audio import rms10


def prepare_guide(x, f0, *, enabled=False):
    """Leave pitch, cuts, the original stem and the mix envelope untouched."""
    if not enabled:
        return x
    x, f0 = np.asarray(x, dtype="f"), np.asarray(f0)
    if x.ndim != 1 or f0.ndim != 1 or len(x) != len(f0) * 160:
        raise ValueError("导唱需为 16 kHz 单声道，每帧 160 个采样点。")
    if not np.isfinite(x).all() or not np.isfinite(f0).all():
        raise ValueError("导唱或音高含非有限值。")

    # Only stable voiced regions. Do not recover pauses, breaths or noise.
    voiced = (f0 >= 70) & (f0 <= 1000)
    if voiced.sum() < 10:
        return x
    level = rms10(x, 16000)
    anchor = np.percentile(level[voiced], 90)
    if anchor < 1e-4:
        return x
    rel = 20 * np.log10(level / anchor)
    gate = voiced * np.clip((rel + 25) / 9, 0, 1)
    weight = np.clip((-rel - 4) / 10, 0, 1) * gate
    # 25 ms smoothing with a short second gate at unvoiced edges.
    weight = gaussian_filter1d(weight, 2.5) * gaussian_filter1d(gate, 1)
    if not np.any(weight):
        return x

    # Broad, zero-phase presence lift. Avoid emphasizing fricative-like frames.
    sos = signal.butter(2, [1400, 3800], btype="bandpass", fs=16000, output="sos")
    presence = signal.sosfiltfilt(sos, x).astype("f")
    ratio = rms10(presence, 16000) / level
    eq = weight * gaussian_filter1d(np.clip((.8 - ratio) / .35, 0, 1), 1.5)
    lift = 10 ** (2.5 * weight / 20) - 1
    detail = (1 + lift) * (10 ** (.9 * eq / 20) - 1)
    # Limit the added signal, avoiding a global renormalization or clipping.
    mag = np.max(np.abs(x.reshape(-1, 160)), axis=1)
    band = np.max(np.abs(presence.reshape(-1, 160)), axis=1)
    cap = maximum_filter1d(mag + .4 * band, 5)
    headroom = np.clip((.98 - cap) / .5, 0, 1)
    lift *= headroom
    detail *= headroom
    out = x.copy()
    grid = np.arange(len(f0)) * 160 + 80
    for i in range(0, len(x), 160000):
        a = slice(i, min(i + 160000, len(x)))
        samples = np.arange(i, a.stop)
        out[a] += x[a] * np.interp(samples, grid, lift)
        out[a] += presence[a] * np.interp(samples, grid, detail)
    return out
