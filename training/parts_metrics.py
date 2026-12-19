"""Low-register tone diagnostics on two unmastered, time-aligned stereo backings."""
import math

import numpy as np
from scipy import fft, signal

from training.mix_evaluate import _inputs, _power


def _spectrum(x, sr):
    """400 ms Hann windows, 80 ms hops. Sum channel powers, never sum the audio."""
    decimation = sr // 2000
    rate = sr / decimation
    width, hop = int(.4*rate), round(.08*rate)
    small = signal.resample_poly(x, 1, decimation, axis=0)
    frames = np.lib.stride_tricks.sliding_window_view(small, width, axis=0)[::hop]
    total = _power(x, width*decimation, hop*decimation)
    win = np.hanning(width)
    nfft = fft.next_fast_len(width*6)
    # A stationary full-level sine in both channels has peak power 0.5.
    z = fft.rfft(frames[:len(total)]*win, n=nfft, axis=-1)
    p = (abs(z[:, :, :math.ceil(400*nfft/rate)])**2).sum(axis=1)/win.sum()**2
    return p, total, rate/nfft


def _peaks(power, hz_per_bin, low, high):
    i = signal.find_peaks(power)[0]
    i = i[(i*hz_per_bin >= low) & (i*hz_per_bin <= high)]
    a, b, c = np.log(np.maximum(power[i[:, None]+[-1,0,1]], 1.e-30)).T
    delta = .5*(a-c)/np.minimum(a-2*b+c, -1.e-16)
    return (i+np.clip(delta,-.5,.5))*hz_per_bin, power[i]


def _cents(a, b):
    return 1200*np.log2(a/b)


def _reference(source, guide, hz_per_bin):
    """Admit only prominent bass estimates independently corroborated by the source."""
    spectra, levels = source
    bass, strength = guide
    active = strength > max(1.e-13, .002*np.percentile(strength,95))
    ref = np.zeros(len(active))
    for i in np.flatnonzero(active):
        f, power = _peaks(bass[i],hz_per_bin,35,175)
        if not len(f):
            continue
        j = power.argmax()
        if power[j] < max(.02*strength[i], 20*np.median(bass[i]), 1.e-13):
            continue
        freq, peaks = _peaks(spectra[i],hz_per_bin,30,180)
        if not len(freq):
            continue
        k = abs(freq-f[j]).argmin()
        if (abs(_cents(freq[k],f[j])) <= 30
                and peaks[k] >= max(.005*levels[i], 12*np.median(spectra[i]), 1.e-13)
                and .05*peaks[k] <= power[j] <= 5*peaks[k]):
            ref[i] = freq[k]
    # Reject short hits and note transitions without looking at either candidate.
    near = abs(np.diff(1200*np.log2(np.maximum(ref,1.)))) <= 40
    stable = np.r_[False,near] & np.r_[near,False]
    return np.where(stable,ref,0.)


def _power_at(p, hz, hz_per_bin):
    # Use a small local maximum to allow modest movement around the nominal tone.
    i = round(hz/hz_per_bin)
    span = max(2,round(.015*i))
    return p[max(0,i-span):i+span+1].max()


def analyze(source, old, new, steps, bass=None, sr=44100):
    """Use fixed source frames and common contrast windows. No source separation."""
    arrays = _inputs(sr,source,old,new,*(() if bass is None else (bass,)))
    steps = float(steps)
    if not math.isfinite(steps) or abs(steps)>12:
        raise ValueError("移调量须在 ±12 个半音内")
    ratio = 2**(steps/12)
    p, level, spacing = _spectrum(arrays[0],sr)
    guide = (p,level) if bass is None else _spectrum(arrays[3],sr)[:2]
    ref = _reference((p,level),guide,spacing)
    frames = np.flatnonzero(ref)
    out = dict(steps=steps, reference="source" if bass is None else "bass",
               total_frames=len(ref), reference_frames=len(frames))
    # Avoid unresolved bands and chords with their own pre-existing target, or
    # with another note that will legitimately move to the original frequency.
    eligible = []
    for i in frames:
        hz = ref[i]
        target = hz*ratio
        if (abs(target-hz) >= 10 and max(_power_at(p[i],target,spacing),
                _power_at(p[i],hz/ratio,spacing)) < .08*_power_at(p[i],hz,spacing)):
            eligible.append(i)
    contrasts = {}
    for key, audio in zip(("old","new"),arrays[1:3]):
        spec, powers, _ = _spectrum(audio,sr)
        matched = []
        for i in frames:
            freq, peaks = _peaks(spec[i],spacing,15,370)
            usable = peaks >= max(.001*powers[i], 10*np.median(spec[i]), 1.e-13)
            err = abs(_cents(freq[usable],ref[i]*ratio))
            if err.size and err.min() <= 35:
                matched.append(err.min())
        contrasts[key] = {}
        for i in eligible:
            a = _power_at(spec[i],ref[i],spacing)
            b = _power_at(spec[i],ref[i]*ratio,spacing)
            if max(a,b) > max(.001*powers[i],10*np.median(spec[i]),1.e-13):
                contrasts[key][i] = 10*math.log10(max(a,1.e-18)/max(b,1.e-18))
        out[key] = dict(matched_frames=len(matched),
                        target_match_35c_pct=100*len(matched)/len(frames) if len(frames)>=4 else None,
                        median_abs_cents=float(np.median(matched)) if len(matched)>=4 else None)
    common = sorted(contrasts["old"].keys() & contrasts["new"].keys())
    out["contrast_frames"] = len(common)
    for key, values in contrasts.items():
        out[key]["original_to_target_db"] = (float(np.median([values[i] for i in common]))
                                             if len(common)>=4 else None)
    out["notes"] = [
        "400 ms 窗、80 ms 步长，参考为原声 35–175 Hz 稳定强峰。有贝斯估计时要求两者同时出现，仍可能含底鼓或其他低音。",
        "命中指输出在目标频率 ±35 音分有显著峰。静音算未命中，音分误差只统计命中窗。低频强峰可能是泛音。",
        "原频与目标峰功率比取两版共同可测窗的中位数。越负代表目标相对更强，不能直接判定原调漏音。排除频差低于 10 Hz 及已有明显和弦冲突的窗口。",
        "各项少于 4 个可用窗时留空。相邻窗口重叠，不代表独立事件数。"]
    return out
