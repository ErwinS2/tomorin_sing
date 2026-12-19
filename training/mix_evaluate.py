"""Paired, CPU-only diagnostics for pitch-shifted stereo backing and aligned mix stems."""
import math

import numpy as np
import pyloudnorm as pyln
from scipy import fft, signal

from cover import audio


def _inputs(sr, *signals):
    if not isinstance(sr, (int, np.integer)) or sr < 12000:
        raise ValueError("需要至少 12 kHz 的整数采样率")
    arrays = tuple(np.asarray(x) for x in signals)
    for x in arrays:
        if (x.ndim != 2 or x.shape[1] != 2 or x.shape != arrays[0].shape
                or len(x) < math.ceil(.4*sr) or x.dtype.kind != "f" or not np.isfinite(x).all()):
            raise ValueError("需要同长、至少 400 ms 的有限浮点立体声音频")
    return arrays


def _pct(x, q=50):
    return float(np.percentile(x, q)) if len(x) else None


def _db(ratio):
    return 10*np.log10(np.maximum(ratio, 1e-12))


def _lufs(x, sr):
    if not np.any(x):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        value = audio.loudness(x) if sr == audio.SR else pyln.Meter(sr).integrated_loudness(x)
    return float(value) if np.isfinite(value) else None


def _levels(x, sr):
    if not np.any(x):
        return dict(lufs=None, dbtp=None)
    if sr == audio.SR:
        peak = float(audio.true_peak(x))
    else:
        peak = 20*math.log10(max(float(abs(x).max()), float(abs(audio.resample(x, sr, 4*sr)).max())))
    return dict(lufs=_lufs(x, sr), dbtp=peak)


def _frames(x, width, hop):
    return np.lib.stride_tricks.sliding_window_view(x, width, axis=0)[::hop]


def _power(x, width, hop):
    return np.mean(_frames(x, width, hop)**2, axis=(1, 2), dtype="d")


def _active(power, ratio):
    # Keep isolated hits even when they occupy less than 5% of the excerpt.
    ref = max(np.percentile(power, 95), .01*power.max(), 1e-14)
    return power > ref*ratio


def _stereo(x, sr, source=None):
    """Signed zero-lag correlation. Avoid cancellation in later mono-free analyses."""
    def values(blocks):
        y = blocks - blocks.mean(-1, keepdims=True, dtype="d")
        l, r = y[:, 0], y[:, 1]
        ll, rr, lr = ((z.mean(-1)) for z in (l*l, r*r, l*r))
        valid = (ll > 1e-14) & (rr > 1e-14)
        rho = np.divide(lr, np.sqrt(ll*rr), out=np.zeros_like(lr), where=valid)
        return np.clip(rho, -1, 1), ll+rr, lr, valid

    rho, total, lr, valid = values(x.T[None])
    width = round(.1*sr)
    corr, energy, _, ok = values(_frames(x, width, width//2))
    active = ok & _active(energy, .001)
    base, usable = (corr, active) if source is None else source
    paired = active & usable
    # Side energy divided by mid + side, defined even for hard panning and L=-R.
    side = float(100*np.clip(.5-lr[0]/total[0], 0, 1)) if total[0] > 1e-14 else None
    out = dict(lr_corr=float(rho[0]) if valid[0] else None, side_energy_pct=side,
               active_windows=int(active.sum()), paired_windows=int(paired.sum()),
               negative_corr_pct=float(100*np.mean(corr[active] < 0)) if active.any() else None,
               median_abs_corr_change=_pct(abs(corr[paired]-base[paired])))
    return out, (corr, active)


def _envelopes(x, sr):
    # Broadband catches kick/snare attacks. The high band also catches cymbal
    # and pick noise on top of sustained bass. Scan channels by energy, not sum.
    high = signal.sosfilt(signal.butter(3, 1800, "highpass", fs=sr, output="sos"), x, axis=0)
    hop = round(.0025*sr)
    power = np.stack([_power(y, 2*hop, hop) for y in (x, high)])
    ref = max(np.percentile(power[0], 95), .01*power[0].max(), 1e-14)
    prior = np.pad(power, ((0, 0), (12, 0)), mode="edge")
    before = np.lib.stride_tricks.sliding_window_view(prior, 10, axis=1)[:, :power.shape[1]].mean(-1)
    rise = _db((power + .001*ref)/(before + .001*ref))
    return power, rise, 1000*hop/sr


def _events(envelopes):
    _, rise, ms = envelopes
    peaks = signal.find_peaks(rise.max(0), height=6., distance=round(100/ms))[0]
    edge = round(110/ms)
    return [(int(i), int(rise[:, i].argmax())) for i in peaks if edge <= i < rise.shape[1]-edge]


def _transients(envelopes, events, reference):
    """Match peaks locally only. Never retime the audio or redetect target windows."""
    power, rise, ms = envelopes
    radius = round(30/ms)
    delays, changes = [], []
    for i, band in events:
        j = i-radius + int(rise[band, i-radius:i+radius+1].argmax())
        if rise[band, j] < 4.:
            continue
        delays.append((j-i)*ms)
        # A 5 ms attack relative to its surrounding 80 ms. Static gain cancels.
        def crest(p, at):
            nearby = p[band, at-16:at+16]
            return _db(p[band, at:at+4].max()/max(float(nearby.mean()), 1e-20))
        changes.append(crest(power, j)-crest(reference[0], i))
    count = len(events)
    return dict(count=count, matched=len(delays), retained_pct=100*len(delays)/count if count else None,
                median_timing_ms=_pct(delays), median_abs_timing_ms=_pct(np.abs(delays)),
                p90_abs_timing_ms=_pct(np.abs(delays), 90), median_crest_change_db=_pct(changes))


def _tones(x, sr):
    """Local sinusoidal peaks in an octave-aware representation for polyphonic material."""
    size = round(.2*sr)
    nfft = fft.next_fast_len(size*2)
    win = np.hanning(size).astype("f")
    frames = _frames(x, size, round(.1*sr))
    active = _active(_power(x, size, round(.1*sr)), .001)
    lo, hi = math.ceil(60*nfft/sr), int(3500*nfft/sr)
    out = []
    for block, valid in zip(frames, active, strict=True):
        if not valid:
            out.append((np.empty(0), np.empty(0)))
            continue
        p = (abs(fft.rfft(block*win, n=nfft))**2).sum(0)
        band = p[lo:hi]
        # Reject diffuse noise. At most twelve local peaks contribute per frame.
        threshold = max(.0025*band.max(), .012*band.sum()*size/nfft, 30*np.median(band), 1e-16)
        k = signal.find_peaks(band, height=threshold)[0]+lo
        k = k[np.argsort(p[k])[::-1][:12]]
        a, b, c = np.log(np.maximum(p[k[:, None]+[-1, 0, 1]], 1e-25)).T
        offset = np.clip(.5*(a-c)/np.minimum(a-2*b+c, -1e-9), -.5, .5)
        midi = 69 + 12*np.log2((k+offset)*sr/nfft/440.)
        out.append((midi, np.sqrt(p[k]).astype("d")))
    return out


def _chroma(notes, weights):
    # Linear interpolation keeps fractional semitone shifts meaningful.
    key = np.floor(notes).astype(int)
    frac = notes-key
    vector = (np.bincount(key % 12, weights*(1-frac), minlength=12)
              + np.bincount((key+1) % 12, weights*frac, minlength=12))
    return vector/max(float(np.linalg.norm(vector)), 1e-20)


def _pitch(reference, actual, steps):
    target, unchanged, coverage, cents, pairs = [], [], [], [], []
    for (notes, weights), (found, energy) in zip(reference, actual, strict=True):
        expected = notes + steps
        freq = 440*2**((expected-69)/12)
        good = (freq >= 60) & (freq <= 3500)
        if not good.any():
            continue
        notes, expected, weights = notes[good], expected[good], weights[good]
        weights = weights/weights.sum()
        if not len(found):
            target.append(0.)
            unchanged.append(0.)
            coverage.append(0.)
            continue
        energy = energy/energy.sum()
        chroma = _chroma(found, energy)
        target.append(_chroma(expected, weights) @ chroma)
        unchanged.append(_chroma(notes, weights) @ chroma)
        # Strongest source components first. Each output peak can explain one
        # reference peak, and a missing one still counts against the denominator.
        dist = 100*(found[None, :]-expected[:, None])
        matched = 0.
        for delta, weight in zip(dist, weights, strict=True):
            j = int(np.abs(delta).argmin())
            if abs(delta[j]) <= 50:
                cents.append(float(delta[j]))
                matched += weight
                dist[:, j] = np.inf
        coverage.append(matched)
        # Independent of requested shift. Competing peaks can be intervals
        # within a chord, so report the dominant bin's share as well.
        pairs.append(((found[None, :]-notes[:, None]).ravel(), np.outer(weights, energy).ravel()))
    mode, share = None, None
    if pairs:
        delta, weight = (np.concatenate(v) for v in zip(*pairs))
        bins = np.rint(delta).astype(int)
        idx = np.bincount(bins-bins.min(), weights=weight).argmax() + bins.min()
        use = bins == idx
        mode = float(np.average(delta[use], weights=weight[use]))
        share = float(100*weight[use].sum()/weight.sum())
    return dict(reference_frames=len(target), paired_frames=len(pairs),
                target_chroma_cosine=float(np.mean(target)) if target else None,
                unchanged_chroma_cosine=float(np.mean(unchanged)) if unchanged else None,
                peak_match_50c_pct=float(100*np.mean(coverage)) if coverage else None,
                matched_peaks=len(cents), median_abs_cents=_pct(np.abs(cents)),
                median_signed_cents=_pct(cents), dominant_peak_shift_st=mode,
                dominant_pair_share_pct=share)


def analyze(backing, old, new, steps, *, sr=44100):
    """Compare two unmastered versions with one unshifted, time-aligned stereo backing."""
    backing, old, new = _inputs(sr, backing, old, new)
    if not math.isfinite(steps):
        raise ValueError("移调量无效")
    steps = float(steps)
    ref = _envelopes(backing, sr)
    events = _events(ref)
    tones = _tones(backing, sr)
    stereo, source = _stereo(backing, sr)
    result = dict(steps=steps, duration_s=len(backing)/sr,
                  events_s=[round((i+1)*ref[2]/1000, 5) for i, _ in events],
                  backing=dict(**_levels(backing, sr), stereo=stereo, transients=_transients(ref, events, ref)))
    for name, y in (("old", old), ("new", new)):
        result[name] = dict(**_levels(y, sr), stereo=_stereo(y, sr, source)[0],
                            transients=_transients(_envelopes(y, sr), events, ref),
                            pitch=_pitch(tones, _tones(y, sr), steps))
    result["notes"] = [
        "仅用原伴奏中宽带或高频能量突增定位，可能包含拨弦和其他乐器。±30 ms 内的匹配率不能当成鼓点识别率。时差和峰均比变化只统计匹配事件。",
        "左右相关性为零时差相关系数，短窗 100 ms。侧声占比反映宽度，相关性和宽度均不表示声场优劣。",
        "200 ms 频谱峰按目标移调比较。音级余弦不区分八度，50 音分内的峰匹配率按原峰幅度加权，音分偏差只含匹配峰。缺失的输出音高按未命中处理。",
        "最常见的峰间距可能来自和弦或泛音，不能当作精确基频或调号。低证据时结合窗口数、峰对占比和试听判断。null 代表无法测量。"]
    return result


def mix_stats(mix, wet, band, *, sr=44100):
    """Measure the final mix and both complete stems at identical post-master gain."""
    mix, wet, band = _inputs(sr, mix, wet, band)
    wet_lu, band_lu = _lufs(wet, sr), _lufs(band, sr)
    width, hop = round(.4*sr), round(.1*sr)
    v, b = (_power(y, width, hop) for y in (wet, band))
    # -24 dB from the vocal's own anchor, -30 dB from the backing's.
    voice = _active(v, 10**(-2.4))
    shared = voice & _active(b, .001)
    ratio = _db(v[shared]/b[shared])
    filt = signal.butter(3, [1000, 4000], "bandpass", fs=sr, output="sos")
    mid_v, mid_b = (_power(signal.sosfiltfilt(filt, y, axis=0), width, hop) for y in (wet, band))
    mid = shared & (mid_v > 1e-6*v) & (mid_b > 1e-6*b)
    active = dict(windows=int(shared.sum()), voice_windows=int(voice.sum()),
                  vocal_minus_band_db_median=_pct(ratio), p10=_pct(ratio, 10), p90=_pct(ratio, 90),
                  presence_windows=int(mid.sum()), presence_1_4khz_db_median=_pct(_db(mid_v[mid]/mid_b[mid])))
    residual = mix.astype("d") - wet - band
    reconstruction = dict(max_abs_error=float(abs(residual).max()),
                          rms_error_dbfs=float(_db(np.mean(residual**2))))
    return dict(**_levels(mix, sr), wet_lufs=wet_lu, band_lufs=band_lu,
                vocal_minus_band_lu=(wet_lu-band_lu if None not in (wet_lu, band_lu) else None),
                stereo=_stereo(mix, sr)[0], active=active, reconstruction=reconstruction, notes=[
                    "峰值采用四倍过采样估计。人声包含混响。两条分轨的 LUFS 独立门控，静音和间奏会影响差值。",
                    "同时活跃的 400 ms 窗口每 100 ms 取一次。宽带与 1–4 kHz 电平差均为人声减伴奏，不能直接判断清晰度或遮蔽。",
                    "残差按混音减人声再减伴奏计算，均方电平下限为 −120 dBFS。母带增益不一致或非线性处理会增大残差。"])
