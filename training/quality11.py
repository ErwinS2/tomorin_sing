"""G candidate dry-voice measurements. All time and pitch masks are fixed on the guide."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from training import scores07 as legacy, hold07, register10
from training.p0_holdout import require


# Key -> (category, share of 100, e-fold error). See 训练记录/架构11/评分标准.md.
TERMS = {
    "envelope_db": ("timbre", 14, 14.),
    "body_mae_db": ("timbre", 6, 7.),
    "timing_ms": ("diction", 7, 20.),
    "onset_excess_db": ("diction", 6, 9.),
    "weak_or_lost_pct": ("diction", 4, 20.),
    "rapid_ms": ("diction", 3, 20.),
    "not_hit_pct": ("pitch", 13, 20.),
    "miss_pct": ("pitch", 5, 12.),
    "edge_excess_db": ("harshness", 7, 6.),
    "residue_excess_db": ("harshness", 8, 9.),
    "period_mae": ("period", 10, .40),
    "high_not_hit_pct": ("register", 5, 25.),
    "light_loss_pct": ("register", 3, 65.),
    "transition_not_hit_pct": ("register", 2, 25.),
    "soft_loss_db": ("dynamics", 4, 6.),
    "jumps_p95_db": ("dynamics", 3, 4.),
}
RECONSTRUCTION = ("envelope_db", "body_mae_db", "light_loss_pct")
C5 = 523.25


def points(errors):
    """No imputation for an entirely unmeasurable risk."""
    out = {}
    for key, (category, weight, scale) in TERMS.items():
        v = errors.get(key)
        require(v is not None and math.isfinite(v) and v >= 0., "误差缺失或无效 "+key)
        out[category] = out.get(category, 0.) + weight*math.exp(-v/scale)
    return dict(score=sum(out.values()), points=out, errors=errors)


def _light_mask(y, n):
    spans = register10.analyze(y, legacy.SR)["falsetto_spans"]
    mask = np.zeros(n, bool)
    for span in spans:
        mask[round(100*span["start_s"]):round(100*span["end_s"])] = True
    return mask


def _boundary(mask, valid):
    boundaries = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    near = np.zeros(len(mask)+1, bool)
    near[boundaries] = True
    return maximum_filter1d(near, 21, mode="constant")[:-1] & valid


def _stable(ref):
    steady = np.zeros(len(ref.valid), bool)
    steady[ref.fixed[ref.period >= .65]] = True
    steady &= minimum_filter1d(ref.valid, 9, mode="constant")
    blocked = np.zeros_like(steady)
    blocked[ref.points] = True
    steady &= ~maximum_filter1d(blocked, 17)
    return np.flatnonzero(steady & (np.arange(len(steady)) % 4 == 0))


@dataclass(frozen=True)
class Panel:
    reference: legacy.Reference
    guide: np.ndarray
    stable: np.ndarray
    high: np.ndarray
    light: np.ndarray
    soft: np.ndarray
    boundary: np.ndarray
    edge_kind: str


def prepare(guide, hz, steps):
    ref = legacy.prepare(guide, hz, steps)
    y = legacy.p0._mono(guide)
    high = ref.valid & (ref.target >= C5)
    light = _light_mask(y, len(ref.valid))
    boundary = _boundary(light, ref.valid)
    kind = "light"
    if not boundary.any():
        boundary = _boundary(high, ref.valid)
        kind = "C5"
    rms = ref.feature["rms"]
    soft = ref.valid & (rms <= np.percentile(rms[ref.valid], 25))
    return Panel(ref, y, _stable(ref), high, light & ref.valid, soft, boundary, kind)


def _spectral(y, frames, target):
    """Return unthresholded dB ratios, also used by the independent regression gates."""
    if not len(frames):
        return dict(edge_p90_db=None, residue_p90_db=None)
    half = round(.020*legacy.SR)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(y, half), half*2)
    taper = np.hanning(half*2)
    hz = np.fft.rfftfreq(2048, 1./legacy.SR)
    band = (hz >= 170) & (hz <= 14000)
    edge = (hz >= 2350) & (hz <= 4750)
    high = (hz >= 4000) & (hz <= 14000)
    top = {"edge_p90_db": [], "residue_p90_db": []}
    for i in range(0, len(frames), 256):
        j = frames[i:i+256]
        power = abs(np.fft.rfft(taper*windows[j*legacy.p0.HOP], n=2048))**2
        base = np.maximum(1.e-16, power[:, band].sum(1))
        f0 = target[j, None]
        gaps = abs(hz[high]-np.rint(hz[high]/f0)*f0) > np.maximum(55., .15*f0)
        top["edge_p90_db"].extend(legacy._db(power[:, edge].sum(1)/base))
        top["residue_p90_db"].extend(legacy._db((power[:, high]*gaps).sum(1)/base))
    return {k: float(np.percentile(v, 90)) for k,v in top.items()}


def _events(ref, feat):
    ratio = float(np.median(feat["rms"][ref.valid])/np.median(ref.feature["rms"][ref.valid]))
    events, rapid_ms, excess = [], [], []
    for k,j in enumerate(ref.points):
        row = legacy.p0._event(j, ref.feature, ref.valid, {"x":feat}, {"x":ratio})
        if not row["eligible"]:
            continue
        out = row["x"]
        rapid = any(abs(ref.points[i]-j) <= 25 for i in (k-1,k+1) if 0 <= i < len(ref.points))
        level, time = out["level_delta_db"], out["centroid_delta_ms"]
        excess.append(24. if level is None else max(0., min(24., abs(level))-3.))
        if rapid:
            rapid_ms.append(60. if time is None else min(60., abs(time)))
        events.append(dict(time_s=float(j/100), rapid=bool(rapid), lost=bool(out["anchor_lost"]),
                           level_db=level, centroid_ms=time))
    return events, rapid_ms, excess


def evaluate(panel, dry):
    ref = panel.reference
    y = legacy.p0._mono(dry)
    old = legacy.evaluate_prepared(ref, y)
    require(np.max(abs(y)) > 1.e-6, "干声为空")
    feat = legacy.p0._features(y)
    hit = (feat["hz"] > 75.) & (legacy._cents(feat["hz"], ref.target) <= 50.)
    n = len(hit)
    errors, counts = {}, {}

    def measure(k, num, value):
        counts[k] = int(num)
        errors[k] = float(value) if num else None
        if num:
            require(math.isfinite(errors[k]) and errors[k] >= 0., "误差无效 "+k)

    def missed(k, mask, good):
        measure(k, mask.sum(), 100.*np.count_nonzero(mask & ~good)/max(1, mask.sum()))

    if ref.info["steps"] == 0:
        a = hold07.spectrum(panel.guide, n)[0]
        b = hold07.spectrum(y, n)[0]
        measure("envelope_db", ref.valid.sum(), np.sqrt(np.mean((a-b)**2,1))[ref.valid].mean())
        body = legacy._body(legacy._at16(y), n)-legacy._body(legacy._at16(panel.guide), n)
        measure("body_mae_db", ref.valid.sum(), abs(body[ref.valid]).mean())
        retained = maximum_filter1d(_light_mask(y,n), 11, mode="constant") & hit
        missed("light_loss_pct", panel.light, retained)
    for k in ("not_hit_pct", "miss_pct"):
        measure(k, old["pitch"]["n"], old["errors"][k])
    measure("period_mae", len(ref.fixed), old["errors"]["period_mae"])
    missed("high_not_hit_pct", panel.high, hit)
    missed("transition_not_hit_pct", panel.boundary, hit)

    events, rapid, excess = _events(ref, feat)
    notes = old["onsets"]
    require(notes["eligible"] == len(events), "字头参考不一致")
    measure("onset_excess_db", len(events), legacy._mean(excess))
    measure("timing_ms", len(events), old["errors"]["timing_ms"])
    measure("weak_or_lost_pct", len(events), 100.*(notes["weak"]+notes["lost"])/max(1,len(events)))
    measure("rapid_ms", len(rapid), legacy._mean(rapid))

    spectral = _spectral(y, panel.stable, ref.target)
    for name, ceiling in (("edge",-7.), ("residue",-25.)):
        ratio = spectral[name+"_p90_db"]
        measure(name+"_excess_db", len(panel.stable), max(0., ratio-ceiling) if ratio is not None else None)

    def centered_db(data):
        db = legacy._db(data["rms"].astype(float)**2)
        return db - np.median(db[ref.valid])

    before, after = centered_db(ref.feature), centered_db(feat)
    drops = np.maximum(0., before-after-6.)[panel.soft]
    measure("soft_loss_db", len(drops), legacy._mean(drops))
    good = np.lib.stride_tricks.sliding_window_view(ref.valid, 4).all(1)
    gaps = abs(after[3:]-after[:-3])-abs(before[3:]-before[:-3])
    measure("jumps_p95_db", good.sum(), np.percentile(np.maximum(0., gaps[good]-4.),95) if good.any() else None)
    return dict(legacy=old, errors=errors, counts=counts, spectral=spectral, events=events,
                boundary=panel.edge_kind, masks={k:legacy._sha(getattr(panel,k)) for k in
                                                ("stable","high","light","soft","boundary")})


def summary(rows):
    """Pool within recording, then give equal weight to recordings, then keys."""
    require(len(rows) == 8 and {(r["id"],r["shift"]) for r in rows} ==
            {(i,k) for i in hold07.IDS for k in (0,7)}, "须具备全部 4 段、两种升调")
    sources = sorted({r["source_sha256"] for r in rows})
    require(len(sources) == 2 and all(sum(r["source_sha256"] == s for r in rows) == 4
                                     for s in sources), "真人录音分组错误")
    by_shift, support = {}, {}
    for step in (0,7):
        clips = [r for r in rows if r["shift"] == step]
        means, ns = {}, {}
        for key in TERMS:
            recordings = []
            ns[key] = 0
            for source in sources:
                relevant = [r for r in clips if r["source_sha256"] == source and r["counts"].get(key)]
                count = sum(r["counts"][key] for r in relevant)
                if count:
                    ns[key] += count
                    recordings.append(sum(r["counts"][key]*r["errors"][key] for r in relevant)/count)
            means[key] = legacy._mean(recordings)
        by_shift[str(step)] = means
        support[str(step)] = ns
    avg = {k:legacy._mean([v[k] for v in by_shift.values() if v[k] is not None]) for k in TERMS}
    notes = {k:sum(r["legacy"]["onsets"][k] for r in rows)
             for k in ("eligible","weak","strong","lost","untimed")}
    return dict(**points(avg), shifts=by_shift, counts=support, onsets=notes)


def comparable(first, second):
    """Reject post-hoc masking or changed guides before comparing estimates."""
    for key in ("counts", "masks", "boundary"):
        require(first[key] == second[key], "支持集不同 "+key)
    require(first["legacy"]["reference"] == second["legacy"]["reference"], "参考不同")


def hold_check(a, b):
    return legacy._decision({
        "lost": b["onsets"]["lost"] <= a["onsets"]["lost"],
        "weak": b["onsets"]["weak"] <= a["onsets"]["weak"]+1,
        "pitch": b["errors"]["not_hit_pct"] <= a["errors"]["not_hit_pct"]+1.,
        "body": b["errors"]["body_mae_db"] <= a["errors"]["body_mae_db"]+1.,
    }, delta=b["score"]-a["score"])


def song_points(row, selected):
    err = row["errors"].copy()
    for key in RECONSTRUCTION:
        err[key] = selected["shifts"]["0"][key]
    return points(err)


def song_check(first, second):
    comparable(first, second)
    a,b = first["legacy"],second["legacy"]
    x,y = first["errors"], second["errors"]
    base, now = a["onsets"],b["onsets"]
    delta = second["score"]-first["score"]
    gates = dict(eligible=a["eligible"] and b["eligible"], weak=now["weak"] <= base["weak"],
                 lost=now["lost"] == 0, untimed=now["untimed"] <= base["untimed"]+1,
                 soft=y["soft_loss_db"] <= x["soft_loss_db"]+.5,
                 pitch=y["not_hit_pct"] <= x["not_hit_pct"]+.3,
                 high=y["high_not_hit_pct"] <= x["high_not_hit_pct"]+.75,
                 period=y["period_mae"] <= x["period_mae"]+.012, score=delta >= -.25)
    for key in ("edge_p90_db", "residue_p90_db"):
        gates[key] = second["spectral"][key] <= first["spectral"][key]+1.
    for i,(low,high) in enumerate(zip(a["registers"],b["registers"],strict=True)):
        gates[f"body_{i}"] = high["n"] == low["n"] >= 300 and high["body_db"] >= low["body_db"]-1.
    return legacy._decision(gates, baseline=first["score"], score=second["score"], delta=delta,
                            contributions=legacy._diff(first["points"],second["points"]),
                            errors_delta=legacy._diff(x,y), reference=a["reference"])
