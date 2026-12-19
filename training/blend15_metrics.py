"""W/X dry voice audit. All windows and categories come from the original guide.

Light high notes are acoustic candidates only. Spectral tilt is affected by
vowel, recording and formants. Matching the guide is a diagnostic, not a goal
to imitate its timbre or a perceptual quality score.
"""
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import median_filter, uniform_filter1d, maximum_filter1d
from training.air14_metrics import HOP, WIDTH, WINDOW, _db, _features, _mono, _runs

KINDS = ("breathy", "light", "transition")


def _measure(y, hz):
    f = _features(y, hz)
    # Same 40 ms Hann window and 25 Hz bins as the airflow audit.
    # Estimate first six harmonic powers and their balance, excluding DC.
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(y, WIDTH//2), WIDTH)[::HOP]
    harm = np.zeros((len(hz), 6))
    for j in range(0, len(hz), 256):
        ix = slice(j, min(j+256, len(hz)))
        power = abs(rfft(windows[ix]*WINDOW))**2
        bins = np.rint(hz[ix, None]*np.arange(1, 7)/25).astype(int)
        indices = bins[:, :, None]+np.arange(-1, 2)
        part = power[np.arange(len(bins))[:, None, None], indices.clip(0, power.shape[1]-1)]
        harm[ix] = part.sum(2)
    h1 = _db(harm[:, 0])
    f["h12"] = h1 - _db(harm[:, 1])
    f["h36"] = h1 - _db(harm[:, 2:].sum(1))
    f["tilt"] = h1 - _db(harm[:, 1:].sum(1))
    # Approximate air share, with compensation for available interharmonic
    # bandwidth at each *own* pitch, bounded at the noise floor.
    f["ratio"] = median_filter(np.clip(f["air"]-f["db"], -42., 0.), 3)
    return f


def _regions(f, hz):
    corr, line = (median_filter(f[k], 5) for k in ("corr", "line"))
    valid = (hz >= 145.) & (hz < 1100.) & (corr > .25) & (f["db"] > -85.) & (f["bright"] < -4.)
    valid[:4] = valid[-4:] = False
    if not valid.any():
        return [], valid
    top = np.percentile(f["db"][valid], 90)
    valid &= f["db"] > top-32.
    anchor = valid & (corr >= .70) & (f["db"] > top-22.)
    soft = f["db"] < top-2.
    airy = valid & (f["ratio"] > -21.) & (corr < .975) & (line < -4.)
    clear = valid & (f["ratio"] < -18.) & (corr >= .75)
    used = np.zeros(len(hz), bool)
    out = []
    # Song-relative high register with a 260 Hz lower bound for male guides.
    # Require sustained H1 dominance, but reject an isolated pure sine.
    high = max(260., np.percentile(hz[valid], 65))
    light = (valid & soft & (hz >= high) & (corr >= .65) & (f["h12"] >= 3.)
             & (f["h36"] >= 4.) & (f["tilt"] < 38.))
    # Reserve steady cores so two transitions cannot consume the entire vowel.
    # Leave up to 60 ms on either edge of long vowels for the transition test.
    for mask, minimum, kind in ((light, 12, "light"), (airy & soft, 7, "breathy")):
        sustained = uniform_filter1d(mask.astype(float), 5) >= .59
        for a, b in _runs(sustained & valid & ~used):
            if b-a >= minimum:
                trim = min((b-a-minimum)//2, 6)
                out.append((a+trim, b-trim, kind))
                used[a+trim:b-trim] = True

    # Require pitched sound on both sides, rejecting jumps between notes.
    # Retain the larger change if prospective 120 ms windows overlap.
    mid = np.arange(6, len(hz)-5)
    left, right = mid-4, mid+3
    smooth = median_filter(f["ratio"], 5)
    change = smooth[right]-smooth[left]
    switch = ((airy[left] & clear[right] & (change <= -6.)) |
              (clear[left] & airy[right] & (change >= 6.)))
    for j in np.flatnonzero(switch)[np.argsort(-abs(change[switch]), kind="stable")]:
        a, b = int(mid[j]-6), int(mid[j]+6)
        if (valid[a:b].all() and not used[a:b].any() and
                hz[a:b].max() <= 1.22*hz[a:b].min()):
            out.append((a, b, "transition"))
            used[a:b] = True

    return sorted(out), anchor


def _event(ref, f, gain, a, b, kind):
    s = slice(a, b)
    def step(x):
        return float(np.median(x[b-5:b])-np.median(x[a:a+5]))
    transition = kind == "transition"
    # Protect the actual level and F0 support. A muted, de-pitched or octave-
    # doubled note must not be rewarded for getting the noise ratio right.
    low = (f["db"][s]-gain < ref["db"][s]-12.) | (f["db"][s] < -95.)
    weak = ((f["corr"][s] < np.minimum(.45, .55*ref["corr"][s])) |
            ((ref["tilt"][s] > -10.) & (f["tilt"][s] < -28.)))
    excess = f["line"][s] - ref["line_ceiling"][s]
    tonal = (f["line"][s] > -8.) & (excess > 4.) & (f["ratio"][s] > -29.)
    return dict(air_mae_db=float(abs(f["ratio"][s]-ref["ratio"][s]).mean()),
                air_db=float(np.median(f["ratio"][s])),
                tilt_mae_db=float(np.median(abs(f["tilt"][s]-ref["tilt"][s]))),
                transition_mae_db=abs(step(f["ratio"])-step(ref["ratio"])) if transition else None,
                harmonic_risk=bool((low | weak).mean() >= .30),
                tone_risk=any(v-u >= 3 for u, v in _runs(tonal)))


def _phase(y, events):
    """Store sufficient statistics for pooled pairwise phase consistency (PPC)."""
    groups = {}
    for kind in KINDS:
        indices = np.array([e["frame"] for e in events if e["kind"] == kind], dtype=int)
        frames = y[indices[:, None]*HOP+np.arange(-WIDTH//2, WIDTH//2)]
        z = rfft(frames*WINDOW)[:, 160:560:4].astype(complex)  # 4–14 kHz, every 100 Hz
        z = z[np.max(abs(z), axis=1) > 1.e-7]
        vec = (z/np.maximum(abs(z), 1.e-12)).sum(0)
        groups[kind] = dict(n=len(z), real=vec.real.tolist(), imag=vec.imag.tolist())
    return groups


def _summary(events, phases, arm):
    rows = [e["arms"][arm] for e in events]
    result = dict(count=len(rows))
    for field in ("air_mae_db", "transition_mae_db", "tilt_mae_db"):
        scores = [r[field] for r in rows if r[field] is not None]
        result[field] = float(np.mean(scores)) if scores else None
    for key in ("harmonic", "tone"):
        label = key+"_risk"
        result[label] = sum(r[label] for r in rows)
        result["new_"+key] = sum(r[label] and not e["arms"]["W"][label]
                                 for r, e in zip(rows, events))
    n = sum(x["n"] for x in phases)
    result.update(phase_count=n, grid_ppc=None, khz_ppc=None)
    if n >= 2:
        p = sum(np.array(x["real"])+1j*np.array(x["imag"]) for x in phases)
        ppc = (abs(p)**2-n)/(n*(n-1))
        khz = np.arange(len(p)) % 10 == 0
        result.update(grid_ppc=float(ppc[~khz].mean()), khz_ppc=float(ppc[khz].mean()))
    return result


def aggregate(reports):
    """Pool event errors and circular phase sums, not per-song percentages."""
    reports = list(reports)
    if not reports or any(set(r["phase"]) != set(reports[0]["phase"]) or
                          r["shift"] != reports[0]["shift"] for r in reports):
        raise ValueError("需提供同一移调量和相同版本的对照")
    events = [e for r in reports for e in r["events"]]
    subsets = {k: [e for e in events if e["kind"] == k] for k in KINDS}
    stats = {}
    for arm in reports[0]["phase"]:
        phases = {k: [r["phase"][arm][k] for r in reports] for k in KINDS}
        total = _summary(events, sum(phases.values(), []), arm)
        total["by_kind"] = {k: _summary(subsets[k], phases[k], arm) for k in KINDS}
        stats[arm] = total
    return dict(counts={k: len(v) for k, v in subsets.items()}, stats=stats)


def _spots(events, arm):
    spots = {key: [] for key in ("improved", "worse", "residual", "changed")}
    for e in events:
        ref, new = e["arms"]["W"], e["arms"][arm]
        key = "transition_mae_db" if e["kind"] == "transition" else "air_mae_db"
        d = new[key]-ref[key]
        item = dict(at=e["time_s"], kind=e["kind"], delta_db=d,
                    air_change_db=new["air_db"]-ref["air_db"])
        flags = ("harmonic_risk", "tone_risk")
        if any(new[k] and not ref[k] for k in flags):
            spots["worse"].append(item)
        elif any(new[k] for k in flags):
            spots["residual"].append(item)
        elif d < -.25:
            spots["improved"].append(item)
        elif d > .25:
            spots["worse"].append(item)
        spots["changed"].append(item)
    spots["changed"].sort(key=lambda x: -abs(x["air_change_db"]))
    spots["improved"].sort(key=lambda x: x["delta_db"])
    spots["worse"].sort(key=lambda x: -x["delta_db"])
    return spots


def analyze(guide, hz, waves, shift=7):
    """Evaluate 44.1 kHz stems using fixed 10 ms guide F0 and the supplied transposition."""
    source = _mono(guide)
    hz = np.asarray(hz, dtype=float)
    n = (len(source)+HOP-1)//HOP
    if (hz.ndim != 1 or abs(len(hz)-n) > 1 or not np.isfinite(hz).all()
            or np.any((hz < 0.) | (hz > 2200.)) or not np.isfinite(shift) or abs(shift) > 24.):
        raise ValueError("需对齐的原调基频及 ±24 半音以内的移调量")
    if "W" not in waves or not all(isinstance(k, str) for k in waves):
        raise ValueError("需要 W 基准及字符串版本名")
    hz = np.pad(hz[:n], (0, max(0, n-len(hz))))
    ref = _measure(source, hz)
    ref["line_ceiling"] = maximum_filter1d(ref["line"], 3)
    windows, anchor = _regions(ref, hz)
    events = [dict(kind=k, frame=(a+b)//2, time_s=(a+b)//2/100., start_s=a/100., end_s=b/100.,
                   guide_air_db=float(np.median(ref["ratio"][a:b])), arms={}) for a, b, k in windows]
    phase = {}
    target = np.where(hz >= 70., hz*2.**(shift/12.), 0.)
    for arm, wave in waves.items():
        y = _mono(wave)
        if len(y) != len(source):
            raise ValueError("整曲采样数不一致")
        f = _measure(y, target)
        gain = float(np.median(f["db"][anchor]-ref["db"][anchor])) if anchor.any() else 0.
        for e, (a, b, k) in zip(events, windows):
            e["arms"][arm] = _event(ref, f, gain, a, b, k)
        phase[arm] = _phase(y, events)
    out = dict(events=events, phase=phase, shift=float(shift))
    out.update(aggregate([out]))
    out["spots"] = {k: _spots(events, k) for k in waves}
    return out
