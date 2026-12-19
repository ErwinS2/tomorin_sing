"""Conservative, stereo-linked cleanup on the original 44.1 kHz singing guide."""
import numpy as np
from scipy import signal
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, maximum_filter1d

from .audio import SR

HOP = SR // 100


def _regions(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return zip(edges[::2], edges[1::2])


def _taper(mask, frames):
    # Zero at both ends. The frame-centre interpolation then never touches
    # samples in rejected frames, even at an isolated unvoiced consonant.
    distance = distance_transform_edt(np.pad(mask, 1))[1:-1]
    return .5 - .5 * np.cos(np.pi * np.clip((distance - 1) / frames, 0, 1))


def _rumble_db(mono):
    # Anti-alias before downsampling: high harmonics must not trigger a low cut.
    decimated = signal.resample_poly(mono, 1, 21)
    low = signal.butter(5, 35, "lowpass", fs=SR // 21, output="sos")
    band = signal.sosfiltfilt(low, decimated)
    trim = min(105, len(band) // 8)
    energy = np.mean(band[trim:len(band)-trim] ** 2)
    return float(10 * np.log10((energy + 1e-24) / (np.mean(mono ** 2) + 1e-24)))


def _highpass(x, hz):
    sos = signal.butter(4, hz, "highpass", fs=SR, output="sos")
    out = np.empty_like(x)
    # Use float64 filter states and generous overlap for stable sub-bass filtering.
    for start in range(0, len(x), 10 * SR):
        stop = min(start + 10 * SR, len(x))
        left, right = max(0, start - SR // 2), min(len(x), stop + SR // 2)
        block = signal.sosfiltfilt(sos, x[left:right], axis=0)
        out[start:stop] = block[start-left:stop-left]
    return out


def _gap_control(power, voiced, ref, stats):
    # Protect at least 250 ms on either side of singing and avoid isolated
    # breaths, transients, low-level digital silence and loud unpitched speech.
    far = distance_transform_edt(~voiced) >= 25
    level = 10 * np.log10(gaussian_filter1d(power, 4) / ref + 1e-16)
    quiet = far & (level > -60) & (level < -27)
    quiet &= maximum_filter1d(power, 11) < ref * .005
    mask = np.zeros_like(voiced)
    for i, j in _regions(quiet):
        if j - i < 50:
            continue
        lo, hi = np.percentile(level[i:j], (10, 90))
        if hi - lo > 12:
            continue
        mask[i:j] = True
        stats["gaps"] += 1
    cut = 6 * _taper(mask, 12)
    stats["gap_seconds"] = int(np.count_nonzero(cut)) / 100
    stats["max_gap_cut_db"] = round(float(cut.max()), 3)
    return cut


def _phrase_control(frames, power, voiced, ref):
    # Group voiced runs separated by <330 ms. Never level the ordinary contrast
    # between a softer verse and a louder chorus.
    grouped = maximum_filter1d(voiced.astype(np.uint8), 33) > 0
    noise = power[(~voiced) & (power > ref * 1e-6)]
    floor = np.percentile(noise, 25) if len(noise) >= 30 else 0
    db = np.zeros(len(power))
    for i, j in _regions(grouped):
        active = voiced[i:j]
        if active.sum() < max(45, .4 * (j - i)):
            continue
        level = np.percentile(power[i:j][active], 75)
        deficit = 10 * np.log10(ref / (level + 1e-20))
        if 10.5 < deficit < 24 and level > 8 * floor:
            db[i:j] = min(3, .45 * (deficit - 10))
    if not np.any(db):
        return db
    # Protect sibilants and pitch-tracker mistakes on the noise floor.
    rough = np.mean(np.diff(frames, axis=1) ** 2, axis=1)
    vowel = voiced & (power > ref * .0015) & (rough < .40 * power)
    return db * _taper(vowel, 5)


def enhance(lead, pitch, report=None):
    """Clean a mono or stereo guide without changing its shape, timing or pitch.

    Pass the original 10 ms F0 from voice.analyze. The original array is never
    written to. A bypass returns the input float32 samples exactly.
    """
    x, f0 = np.asarray(lead, dtype="f"), np.asarray(pitch)
    if x.ndim not in (1, 2) or (x.ndim == 2 and x.shape[1] not in (1, 2)) or not len(x):
        raise ValueError("导唱需为非空的 44.1 kHz 单声道或双声道音频。")
    n = (len(x) + HOP - 1) // HOP
    if n > 1 and f0.ndim == 1 and len(x) % (2 * HOP) == 1 and len(f0) == n - 1:
        f0 = np.pad(f0, (0, 1))
    if f0.ndim != 1 or not n <= len(f0) <= n + 1:
        raise ValueError("导唱长度与每 10 毫秒一帧的原始音高不匹配。")
    if not np.isfinite(x).all() or not np.isfinite(f0).all():
        raise ValueError("导唱或音高含非有限值。")
    f0 = f0[:n]
    voiced = (f0 >= 55) & (f0 <= 1050)
    peak = float(np.max(np.abs(x)))
    stats = dict(applied=False, lowcut_hz=0, rumble_db=None, gaps=0, gap_seconds=0.,
                 max_gap_cut_db=0., phrases=0, max_phrase_gain_db=0.,
                 input_peak=round(peak, 6), output_peak=round(peak, 6),
                 voiced_seconds=int(voiced.sum()) / 100)

    def finish(result):
        if result is not x:
            stats.update(applied=True, output_peak=round(float(np.max(np.abs(result))), 6))
        if report is not None:
            report.update(stats)
        return result

    if voiced.sum() < 20 or peak < 1e-5:
        return finish(x)
    mono = x if x.ndim == 1 else x.mean(axis=1)
    if np.max(np.abs(mono)) < 1e-5:
        return finish(x)
    ratio = _rumble_db(mono)
    stats["rumble_db"] = round(ratio, 2)
    out = x
    if ratio > -27:
        cutoff = int(np.clip(np.percentile(f0[voiced], 3) * .50, 27, 45))
        stats["lowcut_hz"] = cutoff
        out = _highpass(x, cutoff)
        mono = out if out.ndim == 1 else out.mean(axis=1)
        # Avoid introducing overs on a guide which was already near full scale.
        top = float(np.max(np.abs(out)))
        if top > max(.99, peak):
            out *= np.float32(max(.99, peak) / top)
            if out.ndim == 2:
                mono = out.mean(axis=1)
    frames = np.pad(mono, (0, -len(mono) % HOP)).reshape(n, HOP)
    power = np.mean(frames ** 2, axis=1)
    ref = np.percentile(power[voiced], 85)
    if ref < 1e-9:
        return finish(out)
    # Uncertain out-of-range F0 is not sufficient evidence for a silent gap.
    cut = _gap_control(power, f0 > 0, ref, stats)
    boost = _phrase_control(frames, power, voiced, ref)
    if np.any(boost):
        mag = np.max(np.abs(out), axis=1) if out.ndim == 2 else np.abs(out)
        p = np.max(np.pad(mag, (0, -len(mag) % HOP)).reshape(n, HOP), axis=1)
        headroom = 20 * np.log10(.97 / (maximum_filter1d(p, 5) + 1e-12))
        boost = np.minimum(boost, np.maximum(0, headroom))
        stats["max_phrase_gain_db"] = round(float(boost.max()), 3)
        groups = maximum_filter1d(voiced.astype(np.uint8), 33) > 0
        stats["phrases"] = sum(1 for i, j in _regions(groups) if np.any(boost[i:j]))
    if not (np.any(boost) or np.any(cut)):
        return finish(out)
    if out is x:
        out = x.copy()
    grid = (np.arange(n) + .5) * HOP
    gains = 10 ** ((boost - cut) / 20)
    for i in range(0, len(out), 10 * SR):
        end = min(i + 10 * SR, len(out))
        scales = np.interp(np.arange(i, end), grid, gains).astype("f")
        out[i:end] *= scales if out.ndim == 1 else scales[:, None]
    return finish(out)
