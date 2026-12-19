"""CPU-only, frame-level pitch coverage and auditable *candidate* register cues.

The harmonic ratios are raw, not corrected for formants, microphones, source
separation or model EQ. They are screening features, not a physiological
classifier. A clip-level label never turns all frames into measured falsetto.
"""
from __future__ import annotations

import numbers
import unicodedata
import numpy as np
import parselmouth as pm
import soxr
from scipy.ndimage import uniform_filter1d


SR = 16000
HOP = 160
NOTES = dict(g4=392., a4=440., b4=493.88, c5=523.25, d5=587.33,
             e5=659.26, f5=698.46, g5=783.99, a5=880.)
MIN_CORR = .70
MIN_RUN = 14
RULES = dict(
    version=1, step_ms=10, pitch_backend="Praat AC / CC", f0_hz=[85, 1000],
    thresholds_hz=NOTES, voiced_min_rms_p97_fraction=.068,
    clear_min_corr=MIN_CORR, pitch_relative_agreement=.035,
    high_min_run_ms=MIN_RUN*10,
    candidate=dict(min_pitch_hz=392., min_h1_h2_db=3., min_h1_h3to6_db=4.,
                   min_other_harmonics_relative_db=-38., require_frames_per_7=5,
                   min_run_ms=140, analysis_window_ms=40),
    caveat="声学候选，仅供复听。未作共振峰校正，无法仅凭基频、气声或谐波强弱确认假声。"
)


def _pitch(sound, n, key):
    p = getattr(sound, key)(time_step=.01, pitch_floor=75., pitch_ceiling=1050.)
    index = np.rint(((np.arange(n)+.5)*.01-p.x1)/p.dx).astype(int)
    valid = (index >= 0) & (index < p.nx)
    hz = np.zeros(n)
    hz[valid] = p.selected_array["frequency"][index[valid]]
    return hz


def _measure(wave, hz, voiced):
    """24 ms lag correlation and six Hann-projected harmonic powers over 40 ms."""
    n = len(hz)
    corr = np.zeros(n)
    ratios = np.full((n, 3), np.nan)
    y = np.pad(wave, (320, 640))
    win = np.hanning(640)
    selected = np.flatnonzero(voiced)
    for i in range(0, len(selected), 384):
        ids = selected[i:i+384]
        t = ids[:, None]*HOP + HOP//2 + np.arange(-192, 192) + 320
        step = SR/hz[ids, None]
        a = step.astype(int)
        frac = step-a
        u = y[t]
        v = y[t+a]*(1.-frac)+y[t+a+1]*frac
        u -= u.mean(1, keepdims=True)
        v -= v.mean(1, keepdims=True)
        denom = np.sqrt((u*u).sum(1)*(v*v).sum(1))
        corr[ids] = np.clip((u*v).sum(1)/np.maximum(denom, 1.e-16), -1, 1)
        ids = ids[(hz[ids] >= NOTES["g4"]) & (corr[ids] >= MIN_CORR)]
        if not len(ids):
            continue
        frame = y[ids[:,None]*HOP + HOP//2 + np.arange(640)]
        frame = (frame-frame.mean(1, keepdims=True))*win
        phase = np.exp((-2j*np.pi/SR)*hz[ids,None]*np.arange(640))
        z = phase.copy()
        power = np.empty((len(ids), 6))
        for k in range(6):
            power[:, k] = abs((frame*z).sum(1))**2
            z *= phase
        h1 = power[:, 0].clip(1.e-16)
        def relative(p):
            return 10*np.log10(p.clip(1.e-16)/h1)
        ratios[ids] = np.stack((-relative(power[:, 1]), -relative(power[:, 2:].sum(1)),
                                relative(power[:, 1:].sum(1))), 1)
    return corr, ratios


def _runs(mask, minimum=1):
    r = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in r if b-a >= minimum]


def _source(labels):
    if labels is None:
        return [], "unmarked"
    labels = [labels] if isinstance(labels, str) else list(labels)
    if any(not isinstance(t, str) for t in labels):
        raise ValueError("请传入片段自身的唱法标签文本")
    keys = {unicodedata.normalize("NFKC", t).casefold().strip() for t in labels}
    positive = keys & {"假声","假音","裏声","ファルセット","falsetto"}
    negative = keys & {"非假声","实声","真声","胸声","modal","chest","not falsetto"}
    transition = keys & {"真假声转换","真声转假声","假声转真声","真假声切换"}
    status = ("conflict" if positive and negative else "transition" if transition else
              "falsetto" if positive else "modal" if negative else "unmarked")
    return labels, status


def analyze(wave, sr, *, labels=()):
    """Return JSON-safe, local-time measurements for a mono NumPy float clip.

    Pass *only* positive or negative singing-mode tags belonging to this clip in
    labels, never the song's desired skills. Spans use [start_s, end_s).
    """
    x = np.asarray(wave)
    if (x.ndim != 1 or not x.size or x.dtype.kind != "f" or not np.isfinite(x).all() or
            not isinstance(sr, numbers.Real) or not np.isfinite(sr) or sr <= 0):
        raise ValueError("声区分析需要非空、有限的单声道浮点音频和正采样率")
    labels, status = _source(labels)
    duration = x.size/float(sr)
    n = max(1, int(np.ceil(duration*100.-1.e-9)))
    y = x.astype(np.float64)
    if sr != SR:
        y = soxr.resample(y, float(sr), SR)
    y = np.pad(y[:n*HOP], (0,max(0,n*HOP-len(y))))
    rms = np.sqrt(np.mean(y.reshape(n,HOP)**2, 1))
    ref = max(float(np.percentile(rms, 97)), 1.e-8)
    hz, alt = np.zeros(n), np.zeros(n)
    if n >= 8 and rms.max() > 1.e-7:
        sound = pm.Sound(y, sampling_frequency=SR)
        hz, alt = (_pitch(sound, n, k) for k in ("to_pitch_ac", "to_pitch_cc"))
    voiced = (hz >= 85) & (hz <= 1000) & (rms > .068*ref)
    corr, ratios = _measure(y, hz, voiced)
    clear = voiced & (corr >= MIN_CORR)
    agree = clear & (abs(alt-hz) < .035*hz)
    high = clear & (hz >= NOTES["c5"])
    light_base = agree & (hz >= NOTES["g4"])
    # Keep soft vowels and breath as separate observations. Never equate a high
    # pitch, weak level or air noise alone with a register.
    h12, h36, upper = ratios.T
    evidence = light_base & (h12 >= 3.) & (h36 >= 4.) & (upper >= -38.)
    # Six harmonic projections need adequate original audio bandwidth.
    evidence &= (6*hz < .48*sr)
    support = uniform_filter1d(evidence.astype(float), 7, mode="constant") > .70
    light = light_base & support & (upper >= -38.) & (6*hz < .48*sr)
    def seconds(mask):
        return round(int(mask.sum())*.01, 2)
    def freq(q):
        return round(float(np.percentile(hz[voiced], q)), 2) if voiced.any() else None
    def spans(mask, is_light):
        out = []
        for a,b in _runs(mask, MIN_RUN):
            sl = slice(a,b)
            row = dict(start_s=a/100, end_s=b/100, duration_s=(b-a)/100,
                       median_hz=round(float(np.median(hz[sl])), 2),
                       corr=round(float(np.median(corr[sl])), 4),
                       c5_s=seconds(high[sl]))
            if is_light:
                row.update(h1_h2_db=round(float(np.median(h12[sl])), 2),
                           h1_h3to6_db=round(float(np.median(h36[sl])), 2),
                           evidence_s=seconds(evidence[sl]),
                           relative_db=round(20*float(np.log10(np.median(rms[sl])/ref)), 2))
            out.append(row)
        return out
    spans_high, spans_light = spans(high,False), spans(light,True)
    light_s = round(sum(s["duration_s"] for s in spans_light),2)
    best = max((s["duration_s"] for s in spans_light), default=0.)
    eligible = status not in ("modal","conflict")
    backed = status in ("falsetto","transition")
    candidate = eligible and (backed or bool(spans_light))
    confidence = ("source_label" if backed else "review" if not eligible and spans_light else
                  "moderate_proxy" if best >= .25 else "weak_proxy" if spans_light else "none")
    return dict(version=RULES["version"], duration_s=round(duration,7), voiced_s=seconds(voiced),
                p50_hz=freq(50), p95_hz=freq(95), peak_hz=freq(100),
                clear_voiced_s=seconds(clear), clear_c5_s=seconds(high),
                agreed_c5_s=seconds(high & agree & (alt >= NOTES["c5"])),
                longest_c5_s=max(((b-a)/100 for a,b in _runs(high)), default=0.),
                high_spans=spans_high, high_candidate=bool(spans_high) and seconds(high) >= .25,
                soft_high_s=seconds(light_base & (rms <= .5*ref)),
                falsetto_candidate=candidate, falsetto_confidence=confidence,
                falsetto_s=light_s if eligible else 0., longest_falsetto_s=best if eligible else 0.,
                falsetto_on_c5_s=round(sum(s["c5_s"] for s in spans_light),2) if eligible else 0.,
                falsetto_spans=spans_light if eligible else [], falsetto_proxy_s=light_s,
                conflicting_spans=[] if eligible else spans_light,
                source_labels=labels, source_register=status,
                **{name+"_s":seconds(voiced & (hz>=f)) for name,f in NOTES.items()})
