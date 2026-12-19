"""Stereo-linked fallback for retaining percussive energy during backing transposition.

At 44.1 kHz, subtract the returned estimate from the *unshifted* backing,
transpose that residual, then add the estimate once at its original timestamps.
The mask is acoustic: a cymbal and other bright noise may be indistinguishable.
"""
import numpy as np
from scipy import fft
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d


_SR = 44100
_FFT = 2048
_HOP = 512
_OVERLAP = _FFT // _HOP
_BLOCK = 256  # hops per output block, just under three seconds
_HALO = 8     # time median radius 6 plus a smoothing frame and a spare
_WINDOW = np.hanning(_FFT+1)[:-1].astype("f")
_NORM = np.float32(1.) / (_WINDOW.reshape(_OVERLAP, _HOP)**2).sum(axis=0)


def _ramp(x, lo, hi):
    u = np.clip((x-lo)/(hi-lo), 0., 1.)
    return u*u*(3.-2.*u)


_BRIGHT = _ramp(fft.rfftfreq(_FFT, 1/_SR).astype("f"), 2600., 5200.)


def _mask(z, first, length):
    # Channel energy pooling works for wide and even phase-inverted percussion.
    mag = np.hypot(np.abs(z[:, 0]), np.abs(z[:, 1]))
    # Reflection pads the synthesis windows, but its abrupt pitch reversal
    # can resemble a percussion attack. Extend the last real spectrum for
    # mask estimation, unless the only signal is right at the boundary.
    if length >= _FFT:
        a = max(0, -first)
        b = min(len(mag)-1, (length-_FFT)//_HOP - first)
        if a and mag[a].max() >= .03*mag[:a].max():
            mag[:a] = mag[a]
        if b < len(mag)-1 and mag[b].max() >= .03*mag[b+1:].max():
            mag[b+1:] = mag[b]
    floor = 1e-6*mag.max(axis=1, keepdims=True) + 1e-12
    # Frequency-spread bursts rise above their local temporal background.
    # Compare with the nearby spectral peak too: even a rapidly struck bass or
    # piano note often has a narrow, high-energy ridge that must be transposed.
    steady = median_filter(mag, size=(13, 1), mode="nearest")
    spread = median_filter(mag, size=(1, 9), mode="constant")
    peak = maximum_filter1d(mag, 5, axis=1)
    burst = _ramp(spread / (steady + floor), 1.05, 2.45)
    broad = _ramp(spread / (peak + floor), .045, .32)

    # A ringing cymbal outlasts the median's attack window. Keep diffuse highs
    # while leaving locally prominent upper harmonics in the pitched residual.
    environment = uniform_filter1d(mag, 5, axis=0)
    background = median_filter(environment, size=(1, 15), mode="constant")
    prominent = maximum_filter1d(environment, 7, axis=1)
    hiss = _BRIGHT * _ramp(background/(prominent+floor), .18, .53)
    hiss *= _ramp(environment/floor, 100., 500.)  # Ignore the skirts of a single tone.
    combined = np.maximum(burst, hiss)
    # Smooth only the event envelope. A transient must not reopen a steady
    # spectral ridge in either channel.
    return broad * (.6*combined + .4*uniform_filter1d(combined, 3, axis=0))


def _piece(x, begin, count):
    # Frames are anchored to the full track. Every output hop uses all four
    # overlapping windows and the local estimator sees both sides of each cut.
    first = begin - (_OVERLAP-1) - _HALO
    last = begin + count + _HALO  # exclusive
    lo, hi = first*_HOP, (last-1)*_HOP + _FFT
    region = x[max(lo, 0):min(len(x), hi)]
    if not np.isfinite(region).all():
        raise ValueError("伴奏包含无效采样")
    if not np.any(region):
        return np.zeros((count*_HOP, 2), dtype="f")
    if lo < 0 or hi > len(x):
        region = np.pad(region, ((max(0, -lo), max(0, hi-len(x))), (0, 0)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(region, _FFT, axis=0)[::_HOP]
    z = fft.rfft(frames * _WINDOW, axis=-1, workers=1)
    z *= _mask(z, first, len(x))[:, None, :]
    blocks = fft.irfft(z[_HALO:-_HALO], axis=-1, workers=1) * _WINDOW
    out = np.zeros((count, 2, _HOP), dtype="f")
    for j in range(_OVERLAP):
        a = _OVERLAP-1-j
        out += blocks[a:a+count, :, j*_HOP:(j+1)*_HOP]
    return (out*_NORM).transpose(0, 2, 1).reshape(-1, 2)


def percussion(x):
    """Estimate a stereo percussion stem from 44.1 kHz float32 audio, preserving length."""
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != 2 or x.dtype != np.float32:
        raise ValueError("需要 44.1 kHz float32 双声道伴奏")
    out = np.empty(x.shape, dtype="f")
    hops = (len(x)+_HOP-1)//_HOP
    for begin in range(0, hops, _BLOCK):
        a = begin*_HOP
        piece = _piece(x, begin, min(_BLOCK, hops-begin))
        n = min(len(piece), len(x)-a)
        out[a:a+n] = piece[:n]
    return out
