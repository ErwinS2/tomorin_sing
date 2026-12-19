"""Attenuate isolated new treble attacks at syllable starts in the converted stem."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt


_SR = 44100
_HOP = _SR // 300  # Exactly three analysis hops per F0 frame.
_HP = butter(4, 4800, "highpass", fs=_SR, output="sos")


def _levels(x):
    """10 ms RMS levels. Average channel powers so a stereo guide cannot cancel."""
    n = (len(x) + _HOP - 1) // _HOP
    power = np.empty((n, 2))
    # Bound the memory for zero-phase filtering even on full songs.
    for start in range(0, n, 3000):
        stop = min(start + 3000, n)
        a, b = start * _HOP, min(stop * _HOP, len(x))
        lo, hi = max(0, a - 10 * _HOP), min(len(x), b + 10 * _HOP)
        block = x[lo:hi].astype(np.float64, copy=False)
        for k, band in enumerate((block, sosfiltfilt(_HP, block, axis=0))):
            part = band[a-lo:b-lo].reshape(b-a, -1)
            if b % _HOP:
                part = np.pad(part, ((0, stop * _HOP - b), (0, 0)))
            power[start:stop, k] = np.mean(np.square(part.reshape(stop-start, -1)), axis=1)
    levels = 10 * np.log10(np.maximum(1.e-16, uniform_filter1d(power, 3, axis=0)))
    full, high = levels.T
    ref = max(np.percentile(full, 95), full.max() - 20, -80)
    return full - ref, high - ref, high - full


def _rise(db):
    past = minimum_filter1d(db, 7)
    return maximum_filter1d(db, 9) - np.pad(past, (9, 0), mode="edge")[:-9]


def _events(y, guide, pitch):
    total, high, share = _levels(y)
    base, treble, ratio = _levels(guide)
    voiced = np.repeat(pitch > 0, 3)[:len(total)]
    onset = voiced & ~np.r_[False, voiced[:-1]]
    # Also catch a new syllable when pitch tracking bridges two voiced vowels.
    onset |= voiced & (_rise(base) > 6) & (_rise(total) > 4)
    onset &= maximum_filter1d(base, 13) > -28
    near = maximum_filter1d(onset, 25, origin=5)

    # Allow up to 13 ms guide/model timing mismatch. Require excess both in
    # level and in spectral balance to protect natural s/sh, stops and breaths.
    ref_high = maximum_filter1d(treble, 9)
    ref_share = maximum_filter1d(np.where(base > -35, ratio, -60.), 9)
    excess = high - ref_high
    contrast = share - ref_share
    smooth = np.pad(gaussian_filter1d(high, 3), (10, 10), mode="edge")
    prominence = high - np.maximum(smooth[:-20], smooth[20:])
    hits = (near & (high == maximum_filter1d(high, 11)) & (high > -22)
            & (share > -18) & (ref_high < -13) & (ref_share < -5)
            & (excess > 4) & (contrast > 3) & (prominence > 2.5))
    peaks = np.flatnonzero(hits)
    selected = []
    for j in peaks[np.argsort(-high[peaks])]:
        # Demand a short isolated crest, bounded on *both* sides. Never stack
        # reductions on neighbouring peaks, or trim a sustained hiss.
        if j < 10 or j + 10 >= len(high):
            continue
        left, right = j, j
        while left > j - 10 and high[left] > high[j] - 4:
            left -= 1
        while right < j + 10 and high[right] > high[j] - 4:
            right += 1
        if j-left >= 10 or right-j >= 10 or right-left > 13:
            continue
        lo = max(0, (left - 2) * _HOP)
        hi = min(len(y), (right + 3) * _HOP)
        if any(lo < b and hi > a for a, b, *_ in selected):
            continue
        db = min(6., excess[j] * .55, contrast[j] * .65, prominence[j] * .8)
        selected.append((int(lo), int(hi), int(j), float(db), float(excess[j])))
    return sorted(selected)


def process(y, guide, pitch, *, sr=44100):
    """Return a new mono stem and event times relative to its start, in seconds.

    The aligned stereo guide supplies measurements only. F0 is the original
    100 Hz track before transposition. Apply after dynamics riding, before EQ.
    """
    y = np.asarray(y, dtype=np.float32)
    guide, pitch = np.asarray(guide), np.asarray(pitch)
    if sr != _SR or y.ndim != 1 or guide.shape != (len(y), 2):
        raise ValueError("Expected aligned 44100 Hz mono audio and stereo guide")
    frames = (len(y) + 440) // 441
    # The final lone 44.1 kHz sample can round away during 16 kHz analysis.
    if pitch.ndim == 1 and frames > 1 and len(y) % 882 == 1 and len(pitch) == frames - 1:
        pitch = np.pad(pitch, (0, 1))
    if pitch.ndim != 1 or not frames <= len(pitch) <= frames + 2:
        raise ValueError("Expected aligned 100 Hz pitch with up to two padding frames")
    if not all(np.isfinite(x).all() for x in (y, guide, pitch)):
        raise ValueError("Non-finite audio or pitch")
    result = y.copy()
    events = []
    changed = 0
    if len(y) >= 30 * _HOP and np.any(pitch[:frames] > 0):
        for lo, hi, j, db, excess in _events(y, guide, pitch):
            # A raised cosine on each side of the crest keeps the low band,
            # timing and all samples outside this interval intact.
            center = (j + .5) * _HOP
            pos = np.arange(lo, hi) - center
            width = np.where(pos < 0, center - lo, hi - center)
            phase = np.maximum(np.abs(pos) - _HOP, 0) / (width - _HOP)
            envelope = .5 + .5 * np.cos(np.pi * phase)
            a, b = max(0, lo - 10 * _HOP), min(len(y), hi + 10 * _HOP)
            high = sosfiltfilt(_HP, y[a:b])[lo-a:hi-a]
            result[lo:hi] -= (1 - 10 ** (-db / 20)) * envelope * high
            changed += hi - lo
            events.append(dict(time_s=round(center / sr, 6), start_s=round(lo / sr, 6),
                               end_s=round(hi / sr, 6), attenuation_db=round(db, 3),
                               excess_db=round(excess, 3)))
    return result, dict(events=events, count=len(events), changed_ms=round(changed * 1000 / sr, 3),
                        peak_attenuation_db=max((e["attenuation_db"] for e in events), default=0.))
