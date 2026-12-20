"""Paired, CPU-only measurements for RVC 07. See docs/scoring-07.md.

Reuse one prepare(guide, hz, steps) object per recording across all arms.
Use aggregate([compare(e0, f0), compare(e1, f1)]) for the dry-voice decision.
Delivery and mixing checks are separate. No voice model is loaded here.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import soxr
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import butter, sosfiltfilt

from training import p0_metrics as p0

SR = p0.SR


def _rule_file(root):
    # The public edition replaces historical model labels with descriptions.
    # Pin each edition separately, including when an archive shadows the docs.
    archive = root / "训练记录" / "架构07" / "评分标准.md"
    if archive.is_file():
        return archive, "b561fda7dfca128c3e29d542823df116dd011191c009a8d3a3380e96f46022ad"
    return root / "docs" / "scoring-07.md", "af14c4a9034955cc7281d4344ab130061a4988799ac66a88d1deed2da96736a8"


RULES, RULE_DIGEST = _rule_file(Path(__file__).resolve().parents[1])

# Error name -> category, points available, exponential scale, non-inferiority limit.
TERMS = {
    "not_hit_pct": ("melody", 18, 20., .30),
    "miss_pct": ("melody", 8, 12., .25),
    "period_mae": ("period", 20, .4, .012),
    "level_db": ("articulation", 16, 10., .25),
    "timing_ms": ("articulation", 10, 20., .60),
    "attack_db": ("attack", 9, 5., .15),
    "attack_p90_db": ("attack", 6, 5., .35),
    "phrase_db": ("phrase", 13, 8., .20),
}


def _sha(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def _cents(a, b):
    return np.abs(1200*np.log2(np.maximum(a, 1.)/np.maximum(b, 1.)))


def _db(power):
    return 10*np.log10(np.maximum(power, 1.e-14))


def _phrase(rms, active):
    db = _db(gaussian_filter1d(rms.astype(float)**2, 10.))[active]
    return db-np.median(db)


def _at16(y):
    return soxr.resample(y, SR, 16000, quality="VHQ")


def _period(x, frame, freq):
    """Near-centred normalized autocorrelation, independent of Praat detection."""
    data = np.pad(x, 400)
    result = np.empty(len(frame))
    for first in range(0, len(frame), 1024):
        sl = slice(first, first+1024)
        lag = 16000./freq[sl, None]
        pos = 400+160*frame[sl, None]+np.arange(-192, 192)-(lag//2).astype(int)
        right = pos+lag.astype(int)
        frac = lag % 1
        a = data[pos].astype(float)
        b = data[right]*(1.-frac)+data[right+1]*frac
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        norm = np.sqrt(np.sum(a*a, axis=1)*np.sum(b*b, axis=1))
        result[sl] = np.sum(a*b, axis=1)/np.maximum(norm, 1.e-18)
    return result


def _body(x, n):
    def band(low, high):
        sos = butter(2, (low, high), fs=16000, btype="bandpass", output="sos")
        y = sosfiltfilt(sos, x)[:n*160]
        y = np.pad(y, (0, n*160-len(y)))
        return _db(gaussian_filter1d((y.reshape(n, 160)**2).mean(1), 3.))
    return band(180, 900)-band(170, 5400)


@dataclass(frozen=True)
class Reference:
    info: dict
    feature: dict
    valid: np.ndarray
    target: np.ndarray
    quiet: np.ndarray
    points: list
    groups: np.ndarray
    fixed: np.ndarray
    period: np.ndarray
    phrase: np.ndarray


def prepare(guide, hz, steps=7):
    """Prepare a fixed time grid without consulting the generated voice."""
    y = p0._mono(guide)
    hz = np.asarray(hz, dtype=np.float64)
    n = (len(y)+p0.HOP-1)//p0.HOP
    if (hz.ndim != 1 or abs(len(hz)-n) > 1 or not np.isfinite(hz).all() or
            np.any(hz < 0) or not np.isfinite(steps) or abs(steps) > 24):
        raise ValueError("原调基频必须是 100 Hz 非负轨，时长须与导唱相同")
    info = dict(guide_sha256=_sha(guide), hz_sha256=_sha(hz), samples=len(y),
                steps=float(steps), rules_sha256=sha256(RULES.read_bytes()).hexdigest())
    hz = np.pad(hz[:n], (0, max(0, n-len(hz))))
    ref = p0._features(y)
    valid = (ref["hz"] > 75.) & (ref["rms"] > .07*np.percentile(ref["rms"], 97))
    if not valid.any():
        raise ValueError("导唱没有可测的有声帧")
    target = ref["hz"]*(2**(steps/12.))
    valid_cycle = valid & (_cents(ref["hz"], hz) <= 50) & (target >= 75) & (target <= 1050)
    fixed = np.flatnonzero(valid_cycle)
    borders = np.quantile(target[valid], [1/3, 2/3])
    groups = np.searchsorted(borders, target)
    info.update(active_frames=int(valid.sum()), periodic_frames=len(fixed),
                register_hz=borders.tolist(), frames=n)
    return Reference(info, ref, valid, target, ~maximum_filter1d(valid, 101),
                     p0._anchors(ref, valid), groups, fixed,
                     _period(_at16(y), fixed, ref["hz"][fixed]), _phrase(ref["rms"], valid))


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def _consonants(ref, feat):
    scale = float(np.median(feat["rms"][ref.valid])/np.median(ref.feature["rms"][ref.valid]))
    events = [p0._event(i, ref.feature, ref.valid, {"x":feat}, {"x":scale}) for i in ref.points]
    signed = np.array([r["x"]["signed_db"] for r in events])
    items = [r["x"] for r in events if r["eligible"]]
    levels = [v["level_delta_db"] for v in items if v["level_delta_db"] is not None]
    times = [v["centroid_delta_ms"] for v in items if v["centroid_delta_ms"] is not None]
    def penalized(values, limit):
        if not items:
            return None
        return float((np.minimum(abs(np.asarray(values)), limit).sum()
                      + limit*(len(items)-len(values)))/len(items))
    notes = dict(anchors=len(events), eligible=len(items),
                 weak=sum(v < -6. for v in levels), strong=sum(v > 6. for v in levels),
                 lost=len(items)-len(levels), untimed=len(items)-len(times),
                 measured_level_mae_db=_mean(np.abs(levels)), measured_timing_mae_ms=_mean(np.abs(times)),
                 measured_level_bias_db=_mean(levels), measured_timing_bias_ms=_mean(times),
                 attack_bias_db=_mean(signed))
    errors = dict(level_db=penalized(levels, 24.), timing_ms=penalized(times, 60.),
                  attack_db=_mean(abs(signed)),
                  attack_p90_db=float(np.percentile(np.maximum(0., signed), 90)) if len(events) else None)
    return notes, errors


def _pitch(valid, hit, missed):
    n = int(valid.sum())
    ok, lost = int(np.sum(hit & valid)), int(np.sum(missed & valid))
    other = n-ok-lost
    return dict(n=n, hit=ok, missed=lost, off=other, hit_pct=100.*ok/n if n else None,
                miss_pct=100.*lost/n if n else None, off_pct=100.*other/n if n else None)


def _points(errors):
    out = {}
    for k, (group, weight, scale, _) in TERMS.items():
        v = errors[k]
        value = float(weight*np.exp(-v/scale)) if v is not None else 0.
        out[group] = out.get(group, 0.)+value
    return out


def evaluate_prepared(reference, dry):
    ref = reference
    y = p0._mono(dry)
    if len(y) != ref.info["samples"]:
        raise ValueError("干声与导唱的采样点数量不一致，不接受截短或补零")
    feat = p0._features(y)
    hit = (feat["hz"] > 75.) & (_cents(feat["hz"], ref.target) <= 50.)
    missed = feat["hz"] <= 75.
    pitch = _pitch(ref.valid, hit, missed)
    onsets, errors = _consonants(ref, feat)
    x = _at16(y)
    corr = _period(x, ref.fixed, ref.target[ref.fixed])
    errors.update(not_hit_pct=100.-pitch["hit_pct"], miss_pct=pitch["miss_pct"],
                  period_mae=_mean(abs(corr-ref.period)),
                  phrase_db=_mean(abs(_phrase(feat["rms"], ref.valid)-ref.phrase)))
    parts = _points(errors)
    chunks = []
    for i in range(0, len(ref.valid), 2000):
        r = slice(i, i+2000)
        chunks.append(dict(start_s=i/100, **_pitch(ref.valid[r], hit[r], missed[r])))
    body = _body(x, len(ref.valid))
    groups = []
    for j in range(3):
        use = ref.valid & (ref.groups == j)
        groups.append(dict(body_db=float(np.median(body[use])) if use.any() else None,
                           **_pitch(use, hit, missed)))
    rms = feat["rms"].astype(float)
    quiet = float(_db(np.mean(rms[ref.quiet]**2))-_db(np.mean(rms[ref.valid]**2))) if ref.quiet.sum()>100 else None
    valid = (pitch["n"] >= 5000 and len(ref.fixed) >= 3000 and onsets["anchors"] >= 50
             and onsets["eligible"] >= 50 and sum(g["n"] >= 300 for g in groups) >= 2
             and float(rms.max()) > 1.e-6)
    return dict(reference=ref.info.copy(), dry_sha256=_sha(y), eligible=bool(valid),
                score=sum(parts.values()), points=parts, errors=errors, pitch=pitch, onsets=onsets,
                quiet_db=quiet, quiet_frames=int(ref.quiet.sum()), registers=groups, segments=chunks,
                period_bias=_mean(corr-ref.period))


def evaluate(guide, hz, dry, steps=7):
    """Input waveforms at 44.1 kHz and unshifted RMVPE track at 100 Hz."""
    return evaluate_prepared(prepare(guide, hz, steps), dry)


def _decision(checks, **details):
    gates = {name:bool(passed) for name, passed in checks.items()}
    reasons = [k for k, value in gates.items() if not value]
    return dict(passed=not reasons, gates=gates, reasons=reasons, **details)


def _diff(a, b):
    return {k:b[k]-v if v is not None and b[k] is not None else None for k, v in a.items()}


def compare(baseline, candidate):
    """Song-level non-regression only. Pass both comparisons to aggregate."""
    a, b = baseline, candidate
    if a["reference"] != b["reference"]:
        raise ValueError("配对评分的导唱、RMVPE、半音数、评分规则或时标不同")
    change = _diff(a["errors"], b["errors"])
    delta = b["score"]-a["score"]
    gates = dict(eligible=a["eligible"] and b["eligible"], score=delta >= -.20,
                 off_pitch=b["pitch"]["off_pct"] <= a["pitch"]["off_pct"]+.25)
    for key, (_, _, _, limit) in TERMS.items():
        gates[key] = change[key] is not None and change[key] <= limit
    if a["quiet_db"] is not None:
        gates["quiet"] = max(-55., b["quiet_db"]) <= max(-55., a["quiet_db"])+3.
    u, v = a["onsets"], b["onsets"]
    if (u["eligible"], u["anchors"]) != (v["eligible"], v["anchors"]):
        raise ValueError("导唱字头数量不一致")
    for key in ("lost", "untimed", "weak", "strong"):
        extra = 1 if key in ("lost", "untimed") else int(np.ceil(u["eligible"]*.02))
        gates[key] = v[key] <= u[key]+extra
    for group in ("segments", "registers"):
        for i, (x, y) in enumerate(zip(a[group], b[group], strict=True)):
            if x["n"] != y["n"]:
                raise ValueError("音高分母不一致")
            if x["n"] < 300:
                continue
            gates[f"{group}_{i}_hit"] = x["hit_pct"]-y["hit_pct"] <= (2. if group=="segments" else .75)
            if group == "registers":
                gates[f"{group}_{i}_body"] = abs(y["body_db"]-x["body_db"]) <= 2.
    return _decision(gates, baseline=a["score"], score=b["score"], delta=delta,
                     contributions=_diff(a["points"], b["points"]), errors_delta=change,
                     reference=a["reference"].copy())


def aggregate(pairs):
    """Both distinct songs are required. Never average away a per-song failure."""
    if len(pairs) != 2 or len({s["reference"]["guide_sha256"] for s in pairs}) != 2:
        raise ValueError("需要两首不同的整曲对照")
    if len({s["reference"]["rules_sha256"] for s in pairs}) != 1 or any(
            s["reference"]["steps"] != 7 for s in pairs):
        raise ValueError("需要同一版评分规则和升 7 半音")
    means = {k:sum(p[k] for p in pairs)/2 for k in ("baseline", "score", "delta")}
    contrib = {k:sum(p["contributions"][k] for p in pairs)/2 for k in pairs[0]["contributions"]}
    gates = {f"song_{i}":p["passed"] for i, p in enumerate(pairs)}
    gates["net_gain"] = means["delta"] >= .20
    gates["breadth"] = sum(v >= .05 for v in contrib.values()) >= 2
    return _decision(gates, contributions=contrib, **means)


def mix_check(mix, wet, band, gain_db):
    """Validate the raw printed stems and their master, before A/B matching."""
    from cover import audio
    n = len(mix)
    if (not np.isfinite(gain_db) or abs(gain_db)>120 or n<SR//2 or
            any(x.shape != (n, 2) or not np.issubdtype(x.dtype, np.floating)
                or not np.isfinite(x).all() for x in (mix, wet, band))):
        raise ValueError("成品、06、07 应为对齐的 44.1 kHz 浮点立体声数组，增益必须有效")
    gain = np.float32(audio.gain(gain_db))
    maximum = 0.
    for start in range(0, n, SR*10):
        sl = slice(start, start+SR*10)
        stems = wet[sl].astype("f")+band[sl].astype("f")
        maximum = max(maximum, float(abs(mix[sl]-stems*gain).max()))
    peak = float(audio.true_peak(mix))
    level = audio.loudness(mix)
    return _decision(dict(loudness=np.isfinite(level), peak=peak <= -1.1, rebuild=maximum <= 5.e-7),
                     frames=n, lufs=level if np.isfinite(level) else None,
                     dbtp=peak, rebuild_error=maximum)
