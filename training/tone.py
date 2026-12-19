"""CPU spectral-envelope diagnostic for same-singer, same-key reconstruction.

Compare on exactly the same reference and F0 track across models. Lower dB
means a closer broad spectral shape. A different key, room, mic, separation
residue, or a pitch error can change the score. This cannot identify a singer,
measure naturalness, or determine the best formant shift.
"""
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

SR, HOP, FFT = 44100, 441, 2048


def _energy(x, hop):
    frames = np.pad(x, (0, -len(x) % hop)).reshape(-1, hop)
    return np.mean(frames * frames, axis=1, dtype=np.float64)


def _lag(reference, dry):
    """Find one global onset delay in a +/-40 ms range. No per-note warping."""
    hop = HOP // 3

    def contour(wave):
        power = gaussian_filter1d(_energy(wave, hop), 2)
        level = 10 * np.log10(power + max(power.max() * 1e-5, 1e-20))
        return level - gaussian_filter1d(level, 18)

    a, b = contour(reference), contour(dry)
    if len(a) < 60 or min(a.std(), b.std()) < .2:
        return 0
    # An equal-length central range for every shift avoids edge bias.
    a = a[12:-12]
    windows = np.lib.stride_tricks.sliding_window_view(b, len(a))
    den = np.sqrt(np.sum(a*a) * np.einsum("ij,ij->i", windows, windows))
    corr = np.einsum("ij,j->i", windows, a) / np.maximum(den, 1e-15)
    best = int(corr.argmax())
    if corr[best] < .25 or corr[best] - corr[12] < .005:
        return 0
    return (best - 12) * hop


def _envelope(wave, pitch_bins):
    # Equally spaced Mel centers. Broaden both banks with the same reference
    # pitch so high notes do not simply measure differences in harmonic combs.
    centers = np.geomspace(700+180, 700+8000, 32) - 700
    freqs = np.fft.rfftfreq(FFT, 1/SR)
    freqs = freqs[(freqs >= 80) & (freqs <= 11000)]
    start = int(np.ceil(80 * FFT / SR))
    banks = {}
    for key in np.unique(pitch_bins):
        sigma = np.hypot(np.gradient(centers), .6 * key * 100)
        filt = np.exp(-.5*((freqs[None, :] - centers[:, None]) / sigma[:, None])**2)
        banks[key] = (filt/filt.sum(axis=1, keepdims=True)).astype("f")

    # Center each Hann window on its 10 ms cell and limit the FFT working set.
    pad = (FFT-HOP)//2
    wave = np.pad(wave, (pad, FFT), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(wave, FFT)[::HOP]
    window = np.hanning(FFT).astype("f")
    bands = np.empty((len(pitch_bins), len(centers)), dtype="f")
    for i in range(0, len(bands), 384):
        keys = pitch_bins[i:i+384]
        spec = rfft(frames[i:i+len(keys)] * window, axis=1)
        power = np.abs(spec[:, start:start+len(freqs)])**2
        for k in np.unique(keys):
            rows = np.flatnonzero(keys == k)
            bands[i+rows] = np.einsum("ik,jk->ij", power[rows], banks[k])
    bands = gaussian_filter1d(bands, 1.2, axis=0, mode="nearest")
    # Normalize every frame by total band power before the common -55 dB floor.
    bands /= np.maximum(bands.sum(axis=1, keepdims=True), 1e-30)
    return 10 * np.log10(np.maximum(bands, 10**(-55/10)))


def estimate(reference, dry, f0):
    """Compare aligned 44.1 kHz mono floats against a reference 10 ms F0 track.

    Report mean, median and 90th percentile of per-frame RMS band error in dB.
    The denominator uses only reference activity and pitch. Missing dry frames
    remain in the score at the spectral floor and are separately counted.
    Positive lag_ms means the converted voice arrived late.
    """
    reference, dry, f0 = (np.asarray(a, dtype="f") for a in (reference, dry, f0))
    if any(a.ndim != 1 or not a.size or not np.isfinite(a).all()
           for a in (reference, dry, f0)):
        raise ValueError("需要非空、有限的一维人声和基频数组")
    n = (len(reference)+HOP-1)//HOP
    # voice.analyze pads to a 20 ms boundary. A floor-rounded final cell
    # may instead be absent from an externally supplied track.
    if len(reference) != len(dry) or not n-1 <= len(f0) <= n+2 or np.any(f0 < 0):
        raise ValueError("两条人声必须等长，基频须为对应的 10 毫秒非负序列")
    f0 = np.pad(f0[:n], (0, max(0, n-len(f0))))
    lag = _lag(reference, dry)
    if lag:
        dry = np.pad(dry, (max(-lag, 0), max(lag, 0)))[max(lag, 0):][:len(reference)]
    ref_level = np.sqrt(_energy(reference, HOP))
    dry_level = np.sqrt(_energy(dry, HOP))
    voiced = (ref_level > .05*np.percentile(ref_level, 97)) & (f0 >= 55) & (f0 <= 1100)
    dropped = dry_level <= .005*np.percentile(dry_level, 97)
    keys = np.clip(np.rint(f0/100), 2, 11).astype(int)
    a, b = _envelope(reference, keys), _envelope(dry, keys)
    b[dropped] = -55
    error = np.sqrt(np.mean((a-b)**2, axis=1))

    def summary(mask):
        values = error[mask]
        return {
            "source_seconds": len(values)/100,
            "mean_db": round(float(values.mean()), 3) if len(values) else None,
            "median_db": round(float(np.median(values)), 3) if len(values) else None,
            "p90_db": round(float(np.percentile(values, 90)), 3) if len(values) else None,
            "dropout_pct": round(100*float(dropped[mask].mean()), 2) if len(values) else None,
        }

    return {"lag_ms": round(1000*lag/SR, 3), "high_threshold_hz": 392,
            "all_notes": summary(voiced), "high_notes": summary(voiced & (f0 >= 392))}
