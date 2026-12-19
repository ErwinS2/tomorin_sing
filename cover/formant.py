"""Small vocal-tract frequency shifts without retuning the sung notes.

The iterative cepstral envelope follows the True-Envelope approach of
Villavicencio, Röbel and Rodet (ICASSP 2009). The gain limits, masking and
overlap-add below are specific to this offline vocal processor.
"""

from numbers import Real

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d, median_filter

_BLOCK = 128
_CONTEXT = 4


def _periods(power, sr, bias):
    """Estimate local periodicity only for envelope smoothing and gating."""
    lo, hi = int(sr / 1150), int(sr / 70)
    ac = fft.irfft(power, axis=-1)[:, lo-1:hi+2]
    # Remove the window's attenuation of long periods in the autocorrelation.
    ac /= bias[lo-1:hi+2]
    peaks = ac[:, 1:-1]
    peaks = np.where((peaks > ac[:, :-2]) & (peaks >= ac[:, 2:]), peaks, 0)
    best = peaks.max(axis=1)
    # Take the first strong maximum, avoiding multiples of the same period.
    period = lo + (peaks >= .94*best[:, None]).argmax(axis=1)
    period = median_filter(period, 3, mode="nearest")
    energy = power[:, 0] + power[:, -1] + 2*power[:, 1:-1].sum(axis=1)
    corr = best * (2*(power.shape[1]-1)) / np.maximum(energy, 1e-15)
    return period, np.clip((corr-.34)/.42, 0, 1)


def _envelope(power, sr, period):
    """Fit a smooth upper contour in log amplitude, suppressing harmonic ripple."""
    # Sparse harmonics on high notes require a shorter cepstral cutoff.
    period = np.minimum(period, sr/105).astype("f")
    q = np.arange(power.shape[1], dtype="f") / period[:, None]
    lifter = .5 + .5*np.cos(np.pi*np.clip((q-.28)/.40, 0, 1))
    peaks = .5*np.log(np.maximum(power, power.max(axis=1, keepdims=True)*1e-10 + 1e-20))
    env = peaks
    for _ in range(7):
        cepstrum = fft.idct(np.maximum(env, peaks), type=1)
        env = fft.dct(cepstrum*lifter, type=1)
    return env


def _process(frames, win, sr, bias, band, coords):
    """Return a zero-phase correction, with no oscillator or phase reset."""
    spec = fft.rfft(frames * win)
    power = np.abs(spec)**2
    period, voice = _periods(power, sr, bias)
    # Broadband breaths and high-frequency fricatives should retain their color.
    total = power.sum(axis=1)
    core = (power * band).sum(axis=1)
    voice *= np.clip((core/np.maximum(total, 1e-15)-.15)/.5, 0, 1)
    active = (voice > 0) & (core > 1e-10)
    if not active.any():
        return None

    env = _envelope(power[active], sr, period[active])
    left, fraction = coords
    warped = env[:, left]*(1-fraction) + env[:, left+1]*fraction
    # Interpolate only the envelope. The frequencies and phases of individual
    # overtones come from the original complex spectrum.
    diff = np.zeros_like(power)
    diff[active] = np.clip(warped-env, -1.6, 1.6)
    diff = gaussian_filter1d(diff, 1, axis=0, radius=3)
    # Compensate the change in vowel energy before blending in the effect.
    new = (power * band * np.exp(2*diff)).sum(axis=1)
    diff += .5*np.log((core+1e-15)/(new+1e-15))[:, None]
    diff = np.clip(diff, -1.8, 1.8) * band * voice[:, None]
    return fft.irfft(spec * np.expm1(diff)) * win


def shift_formants(x, semitones, sr=44100):
    """Warp a mono singing voice's spectral envelope by –3 to +3 semitones.

    Positive settings move resonances upward. Apply after all pitch processing
    and before dynamic level matching. The requested ratio is approximate,
    especially for high notes with few harmonics. Zero is a bit-exact bypass.
    """
    if not isinstance(semitones, Real) or not -3 <= semitones <= 3:
        raise ValueError("共振峰调整范围为 -3 至 +3 半音。")
    if not isinstance(sr, (int, np.integer)) or not 8000 <= sr <= 192000:
        raise ValueError("共振峰处理需要 8 至 192 kHz 采样率。")
    x = np.asarray(x, dtype="f")
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("共振峰处理需要有效的单声道歌声。")
    if not semitones or not len(x):
        return x

    size = 2 ** round(np.log2(.046*sr))
    hop = size // 8
    win = (.5-.5*np.cos(np.arange(size)*2*np.pi/size)).astype("f")
    bias = fft.irfft(np.abs(fft.rfft(win))**2)
    bias /= bias[0]
    freq = fft.rfftfreq(size, 1/sr).astype("f")
    high = min(7600, .40*sr)
    band = np.clip((freq-65)/105, 0, 1) * np.clip((high-freq)/(.3*high), 0, 1)
    k = np.minimum(np.arange(len(freq))*2**(-float(semitones)/12), len(freq)-1)
    left = np.minimum(k.astype(np.intp), len(freq)-2)
    coords = left, (k-left).astype("f")

    # Analyze with context on both sides of each block. Write each frame once.
    # The sum of squared periodic Hann windows at 8x overlap is exactly three.
    y = x.copy()
    first = 1-size//hop
    last = (len(x)+hop-1)//hop
    for start in range(first, last, _BLOCK):
        stop = min(last, start+_BLOCK)
        a = (start-_CONTEXT)*hop
        b = (stop+_CONTEXT-1)*hop + size
        block = np.pad(x[max(a, 0):min(b, len(x))], (max(0, -a), max(0, b-len(x))))
        frames = np.lib.stride_tricks.sliding_window_view(block, size)[::hop]
        delta = _process(frames, win, sr, bias, band, coords)
        if delta is None:
            continue
        delta /= 3
        for i, frame in enumerate(delta[_CONTEXT:-_CONTEXT], start):
            pos = i*hop
            lo, hi = max(0, pos), min(len(y), pos+size)
            y[lo:hi] += frame[lo-pos:hi-pos]
    return y
