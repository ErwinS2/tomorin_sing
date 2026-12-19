"""CPU diagnostics for four aligned, loudness-matched 16 s dry vocal takes.

Pitch and level statistics retain the body_render definitions. Harmonic power
is measured at *each output's* detected F0, then compared on common frames.
High-frequency unvoiced frames are a proxy for fricatives, not phone labels.
The measured differences locate listening targets, not a quality ranking.
"""
import numpy as np
from scipy.fft import rfft

from cover import audio
from training.paired_check import praat

SR, HOP = audio.SR, audio.SR // 100
CORE = slice(4 * SR, 20 * SR)
KEYS = "ABCD"
C4, G4 = 440 * 2**(-9/12), 440 * 2**(-2/12)


def _mono(x, seconds):
    if x.shape != (seconds * SR, 2) or not np.isfinite(x).all():
        raise ValueError(f"需要对齐的 {seconds} 秒 44.1 kHz 双声道音频")
    return x.mean(axis=1, dtype=np.float32)


def _spectra(x, f0):
    """46 ms Hann spectra at 10 ms intervals. Integrate non-overlapping bands."""
    size, fft = 2048, 4096
    padded = np.pad(x, size//2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::HOP][:len(f0)]
    power = np.abs(rfft(frames * np.hanning(size).astype("f"), n=fft))**2
    sums = power.cumsum(axis=-1, dtype=np.float64)
    hf = sums[:, round(10000 * fft / SR)] - sums[:, round(4000 * fft / SR)]
    fraction = hf / np.maximum(sums[:, -1], 1e-20)
    # Keep several FFT bins on either side for vibrato and pitch uncertainty.
    center = f0[:, None] * np.arange(1, 9)
    width = np.minimum(.35 * f0, np.clip(.2 * f0, 40., 85.))[:, None]
    lo = np.rint((center-width) * fft / SR).astype(int)
    hi = np.rint((center+width) * fft / SR).astype(int)
    i = np.arange(len(f0))[:, None]
    harmonics = sums[i, hi] - sums[i, lo]
    total = np.maximum(harmonics.sum(axis=1), 1e-20)
    return harmonics/total[:, None], 10*np.log10(np.maximum(hf, 1e-20)), fraction


def _stat(x, mask, pct=50):
    # Do not summarize a register or consonant from just a few frames.
    return round(float(np.percentile(x[mask], pct)), 4) if mask.sum() >= 10 else None


def _balances(power):
    def ratio(a, b):
        # Bound the contribution of partials more than 40 dB below total power.
        return 10*np.log10(np.maximum(a, 1e-4)/np.maximum(b, 1e-4))

    body = ratio(power[:, 1:4].sum(1), power[:, 0])
    balance = ratio(power[:, :4].sum(1), power[:, 4:].sum(1))
    return body, balance


def _registers(power, baseline, common, target):
    body, balance = _balances(power)
    body_a, balance_a = _balances(baseline)
    masks = dict(all=common, low=common & (target<C4), mid=common & (target>=C4) & (target<G4),
                 high=common & (target>=G4))
    # Median of paired changes, not a difference of medians on separate vowels.
    return {k: dict(seconds=int(m.sum())/100, h2_4_vs_h1_db=_stat(body, m),
                    h1_4_vs_h5_8_db=_stat(balance, m),
                    h2_4_vs_h1_change_db=_stat(body-body_a, m),
                    h1_4_vs_h5_8_change_db=_stat(balance-balance_a, m))
            for k, m in masks.items()}


def _review(pair, change, shape):
    """Find 400 ms D-A differences well inside voiced phrases, separated by 1.5 s."""
    width = 40
    kernel = np.ones(width)
    count = np.convolve(pair, kernel, "valid")

    def rolling(values):
        return np.convolve(np.where(pair, values, 0), kernel, "valid") / np.maximum(count, 1)

    # Clip isolated spikes so they cannot dominate a sustained vowel.
    score = rolling(np.minimum(np.hypot(change, shape), 12.))
    score[count < 32] = 0
    spots = []
    for _ in range(3):
        i = int(score.argmax())
        if score[i] < .01:
            break
        spots.append(dict(offset_s=i/100, duration_s=width/100,
                          change_db=round(float(rolling(change)[i]), 2),
                          harmonic_shape_db=round(float(rolling(shape)[i]), 2)))
        score[max(0, i-150):i+151] = 0
    return spots


def analyze(guide, waves, step=5):
    x = _mono(guide, 24)[CORE]
    src = audio.resample(x, SR, 16000)
    f0, rms = praat(src), audio.rms10(src, 16000)
    anchor = np.percentile(rms, 97)
    active = (f0 > 75) & (rms > .05 * anchor)
    if active.sum() < 100:
        raise ValueError("清浊评测有效参考不足")
    low, high = np.percentile(rms[active], [25, 75])
    quiet, strong = active & (rms <= low), active & (rms >= high)
    target = f0 * 2**(step/12)
    _, _, hiss = _spectra(x, f0)
    unvoiced = (np.convolve(f0 > 75, np.ones(5), "same") == 0)
    unvoiced &= (rms > .03*anchor) & (hiss > .15)
    # Exclude the matched 75 ms playback fades and the analysis window edge.
    interior = np.ones(len(f0), bool)
    interior[:10] = interior[-10:] = False
    rows, level, highband, cents, power, pairs = {}, {}, {}, {}, {}, {}
    for k in KEYS:
        y = _mono(waves[k+"_dry"], 16)
        hz = praat(audio.resample(y, SR, 16000))
        error = cents[k] = 1200*np.log2(np.maximum(hz, 1)/np.maximum(f0, 1)) - 100*step
        db = level[k] = 20*np.log10(audio.rms10(y) + 1e-8)
        rows[k] = dict(within_50_cents_pct=round(100*float(np.mean(abs(error[active]) <= 50)), 3),
                       undetected_s=int(np.sum(hz[active] < 75))/100,
                       quiet_median_db=float(np.median(db[quiet])),
                       strong_median_db=float(np.median(db[strong])))
        power[k], highband[k], _ = _spectra(y, hz)
        ok = active & interior & (rms > .08*anchor) & (db > np.percentile(db, 97) - 24)
        ok &= (hz > 75) & (abs(error) <= 50) & (abs(error-cents["A"]) <= 25)
        pairs[k] = np.convolve(ok, np.ones(5), "same") == 5

    common = np.logical_and.reduce(list(pairs.values()))
    # Reference-defined mask, including any frames lost in a candidate output.
    fricative = unvoiced & interior & (level["A"] > max(-70., np.percentile(level["A"], 97) - 35))
    fricative &= highband["A"] > np.percentile(highband["A"], 97) - 30
    for k in KEYS:
        pair = pairs[k] & pairs["A"]
        rows[k]["registers"] = _registers(power[k], power["A"], common, target)
        # Remove constant gain. Weight partial-level changes by mean relative
        # power, so noise in a nearly absent harmonic gets negligible weight.
        delta = level[k] - level["A"]
        gain = np.median(delta[pair]) if pair.any() else np.median(delta[active])
        change = delta - gain
        diff = 10*np.log10(np.maximum(power[k], 1e-4)/np.maximum(power["A"], 1e-4))
        shape = np.sqrt(np.sum((power[k]+power["A"])*.5*diff**2, axis=1))
        hf = highband[k] - highband["A"] - gain
        rows[k]["vs_A"] = dict(
            voiced_s=int(pair.sum())/100,
            harmonic_shape_median_db=_stat(shape, pair),
            harmonic_shape_p90_db=_stat(shape, pair, 90),
            level_abs_median_db=_stat(abs(change), pair),
            unvoiced_s=int(fricative.sum())/100,
            unvoiced_hf_delta_db=_stat(hf, fricative),
            unvoiced_hf_drop_6db_pct=(round(100*float(np.mean(hf[fricative] <= -6)), 3)
                                     if fricative.sum() >= 10 else None))
        if k == "D":
            review = _review(pair, change, shape)
    return dict(reference_voiced_s=int(active.sum())/100, analysis=rows, review=review)
