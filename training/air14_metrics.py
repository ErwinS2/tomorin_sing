"""Guide-selected air windows for comparing aligned dry stems, no pitch tracker.

These are acoustic screening rules, not breath labels or perceptual scores.
The unvoiced (inhale) bin is deliberately conservative: long broadband noise
near a pause, excluding strongly sibilant spectra. It can still contain leakage.
"""
import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import maximum_filter1d, median_filter

SR, HOP = 44100, 441
KINDS = ("inhale", "breathy", "transition")
RISKS = ("tone", "spike", "periodic")
WIDTH = 4 * HOP
WINDOW = np.hanning(WIDTH).astype("f")
OVERLAP = np.correlate(WINDOW, WINDOW, "full")[WIDTH-1:] / (WINDOW @ WINDOW)


def _mono(y):
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.floating):
        raise ValueError("请提供浮点波形")
    if y.ndim == 2 and y.shape[1] in (1, 2):
        y = y.mean(axis=1)
    if y.ndim != 1 or len(y) < SR // 2 or not np.isfinite(y).all():
        raise ValueError("波形需为至少半秒的有限单声道或双声道音频")
    return y.astype("f", copy=False)


def _db(power):
    return 10. * np.log10(np.maximum(power, 1.e-20))


def _features(y, f0):
    """40 ms Hann spectrum every 10 ms. Work in batches, retaining scalars only."""
    n = len(f0)
    padded = np.pad(y, WIDTH // 2)
    x = np.lib.stride_tricks.sliding_window_view(padded, WIDTH)[::HOP][:n]
    bands = np.arange(20, 500) * 25.  # 500–12475 Hz
    features = {name: np.empty(n) for name in
                ("db", "bright", "air", "line", "repeat", "corr", "edge")}
    for first in range(0, n, 256):
        s = slice(first, first+256)
        chunk = x[s]
        p = abs(rfft(chunk * WINDOW))**2
        p[:, :4] = 0.
        p[:, 560:] = 0.
        total = p.sum(1)
        features["db"][s] = _db(total * (2. / (WIDTH * (WINDOW @ WINDOW))))
        features["bright"][s] = _db(p[:, 220:].sum(1)) - _db(total)

        # Hann-windowed autocorrelation. Only the unpitched part is screened
        # for invented periodicity. Correct the known-F0 gate for window decay.
        ac = irfft(p, n=WIDTH)
        ac /= np.maximum(ac[:, :1], 1.e-20)
        features["repeat"][s] = ac[:, 110:552].max(1)  # 2.5–12.5 ms
        lag = np.rint(SR / np.maximum(f0[s], 70.)).astype(int)
        features["corr"][s] = ac[np.arange(len(chunk)), lag] / OVERLAP[lag]

        # Exclude the expected, shifted harmonic comb on pitched frames.
        # Correct band energy for the number of retained bins, and use the
        # same correction for all arms. Line fraction is dimensionless.
        base = np.maximum(f0[s, None], 1.)
        radius = np.minimum(.36 * base, np.maximum(52., .009 * bands))
        free = (f0[s, None] < 70.) | (abs(bands - base * np.rint(bands/base)) > radius)
        residual = p[:, 20:500] * free
        energy = residual.sum(1)
        area = len(bands) / free.sum(1).clip(min=1)
        features["air"][s] = _db(energy * area * (2. / (WIDTH * (WINDOW @ WINDOW))))
        line = (residual[:, :-2] + residual[:, 1:-1] + residual[:, 2:]).max(1)
        features["line"][s] = np.where(energy > 1.e-18, _db(line) - _db(energy), -200.)

        # A 10 ms first-difference peak is sensitive to short discontinuities,
        # including clicks far shorter than the 40 ms spectral window.
        center = chunk[:, WIDTH//2-220:WIDTH//2+222]
        peaks = abs(np.diff(center, axis=1)).max(1)
        features["edge"][s] = _db(peaks**2)
    return features


def _runs(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in changes.reshape(-1, 2)]


def _long(mask, frames):
    out = np.zeros_like(mask)
    for a, b in _runs(mask):
        if b-a >= frames:
            out[a:b] = True
    return out


def _regions(ref, hz):
    """Partition windows using the original unshifted guide exclusively."""
    level = ref["db"]
    voiced = hz >= 70.
    strong = voiced & (ref["corr"] >= .55) & (level > level.max()-30.)
    anchor = strong if strong.sum() >= 10 else np.zeros_like(strong)
    top = np.percentile(level[anchor] if anchor.any() else level, 90)
    # Avoid digital silence, a few milliseconds of a plosive and bright /s/.
    broad = ((level > max(-85., top-38.)) & (ref["bright"] < -3.5)
             & (ref["air"] > level-23.))
    broad[:4] = broad[-4:] = False
    if anchor.any():
        broad &= level < top-3.
    quiet = maximum_filter1d(_long(level < top-35., 5), 33)
    inhale = broad & ~voiced & (ref["repeat"] < .36) & (ref["line"] < -6.)
    # On a pitched source a moving harmonic may briefly leak into the
    # interharmonic bins. Measure sustained voicing and reject a dominant
    # leaked line over 50 ms instead of enforcing a noise-only spectrum.
    corr = median_filter(ref["corr"], 5)
    breathy = (broad & voiced & (corr > .2) & (corr < .94)
               & (median_filter(ref["line"], 5) < -2.5))
    air = _long(inhale | breathy, 5)
    stable = _long(strong & ~air, 5)
    # Reserve the air side of each switch (up to 70 ms), avoiding the first
    # full vowel and never double-counting a frame as two kinds of evidence.
    # Don't consume an entire short, pitched, breathy vowel with its two edges.
    switch = np.zeros_like(air)
    for a, b in _runs(air):
        left = bool(stable[max(0, a-4):a].any())
        right = bool(stable[b:b+4].any())
        reserve = 7
        if breathy[a:b].all() and b-a >= 7:
            reserve = min(7, (b-a-7) // max(1, left+right))
            if reserve < 4:
                continue
        if left:
            switch[a:min(b, a+reserve)] = True
        if right:
            switch[max(a, b-reserve):b] = True
    events = [(a, b, "transition") for a, b in _runs(switch)]
    for a, b in _runs(inhale & ~switch):
        if b-a >= 13 and (quiet[a:b].any() or b-a >= 25):
            events.append((a, b, "inhale"))
    for a, b in _runs(breathy & ~switch):
        if b-a >= 7:
            events.append((a, b, "breathy"))
    return sorted(events), anchor


def _compare(ref, test, hz, gain, regions):
    """Apply absolute and source-relative gates before reporting a risk."""
    # Ignore a narrow peak if already present nearby in the guide, or if the
    # residual is 15 dB down. No credit for attenuating the entire segment.
    air_delta = test["air"] - ref["air"] - gain
    audible = air_delta > -15.
    line = test["line"]
    excess = line - maximum_filter1d(ref["line"], 3)
    tone = (line > -8.) & (excess > 4.) & audible
    repeat = test["repeat"]
    increase = repeat - maximum_filter1d(ref["repeat"], 3)
    periodic = (hz < 70.) & (repeat > .38) & (increase > .2) & audible
    edge = test["edge"] - gain
    rise = edge - median_filter(edge, 9)
    source_rise = ref["edge"] - median_filter(ref["edge"], 9)
    spike = ((rise > 9.) & (rise > maximum_filter1d(source_rise, 3)+6.)
             & (edge > maximum_filter1d(ref["edge"], 3)+6.))
    rows = []
    for a, b, _ in regions:
        ix = slice(a, b)
        # Tonal and repeated energy must persist. A click may only last 1 frame.
        masks = (_long(tone[ix], 3), spike[ix], _long(periodic[ix], 3))
        flags = {k: bool(mask.any()) for k, mask in zip(RISKS, masks)}
        offsets = np.flatnonzero(masks[0] | masks[1] | masks[2])
        frame = a + int(offsets[0]) if len(offsets) else (a+b)//2
        delta = float(np.median(air_delta[ix]))
        rows.append(dict(**flags, risk=any(flags.values()), weak=delta < -6.,
                         at=frame / 100., air_delta_db=delta,
                         peak_line_db=float(line[ix].max()),
                         peak_repeat=float(repeat[ix][hz[ix] < 70.].max())
                         if np.any(hz[ix] < 70.) else None,
                         peak_edge_rise_db=float(rise[ix].max())))
    return rows


def _summary(events, arm):
    base = [e["arms"]["G"] for e in events]
    trial = [e["arms"][arm] for e in events]
    counts = {k: sum(row[k] for row in trial) for k in (*RISKS, "risk", "weak")}
    changes = {
        "improved": lambda g, t: g["risk"] and not (t["risk"] or t["weak"]),
        "worse": lambda g, t: not g["risk"] and t["risk"],
        "residual": lambda g, t: g["risk"] and t["risk"],
        "new_weak": lambda g, t: not g["weak"] and t["weak"],
    }
    spots = {}
    for name, qualifies in changes.items():
        picked = []
        for e, g, t in zip(events, base, trial):
            if not qualifies(g, t):
                continue
            target = g if name == "improved" else t
            reasons = [k for k in RISKS if target[k]] if name != "new_weak" else ["weak"]
            picked.append(dict(at=target["at"], kind=e["kind"], reasons=reasons,
                               air_delta_db=t["air_delta_db"]))
        counts[name] = len(picked)
        spots["weak" if name == "new_weak" else name] = picked
    for key in ("air_delta_db", "peak_line_db", "peak_repeat", "peak_edge_rise_db"):
        values = [r[key] for r in trial if r[key] is not None]
        counts["median_" + key] = float(np.median(values)) if values else None
    return dict(count=len(trial), **counts), spots


def analyze(guide, hz, waves, shift=7):
    """Compare 44.1 kHz float stems against G. hz is unshifted and sampled at 100 Hz.

    The input guide sets all time windows, including zero-F0 frames. Risk is
    the union of tone, spike and periodic. Weak is a separate level guard.
    Each event counts once. Empty groups retain zero counts and null medians.
    """
    source = _mono(guide)
    n = (len(source) + HOP-1) // HOP
    hz = np.asarray(hz, dtype=float)
    if (hz.ndim != 1 or abs(len(hz)-n) > 1 or not np.isfinite(hz).all()
            or np.any((hz < 0.) | (hz > 2200.))):
        raise ValueError("需提供与导唱对齐的 100 Hz 原调基频轨")
    if not np.isfinite(shift) or abs(shift) > 24:
        raise ValueError("移调量须在 ±24 个半音内")
    if "G" not in waves or not all(isinstance(k, str) for k in waves):
        raise ValueError("需包含 G 基准干声并使用字符串版本名")
    hz = np.pad(hz[:n], (0, max(0, n-len(hz))))
    ref = _features(source, hz)
    regions, anchor = _regions(ref, hz)
    events = [dict(kind=kind, start_s=a/100., end_s=b/100., time_s=(a+b)/200., arms={})
              for a, b, kind in regions]
    stats, spots = {}, {}
    for name, y in waves.items():
        dry = _mono(y)
        if len(dry) != len(source):
            raise ValueError("各版干声和导唱必须逐样本等长")
        features = _features(dry, np.where(hz >= 70., hz * 2.**(shift/12.), 0.))
        # A muted song has no usable gain anchor. Never amplify the numerical
        # floor until it appears to contain a full-level residual.
        valid = anchor.any() and np.median(features["db"][anchor]) > -120.
        gain = float(np.median(features["db"][anchor]-ref["db"][anchor])) if valid else 0.
        for e, values in zip(events, _compare(ref, features, hz, gain, regions), strict=True):
            e["arms"][name] = values
        stats[name] = dict(gain_db=gain, gain_anchored=bool(valid))
    groups = {k: [e for e in events if e["kind"] == k] for k in KINDS}
    for name in waves:
        total, spots[name] = _summary(events, name)
        stats[name].update(total, by_kind={k: _summary(v, name)[0] for k, v in groups.items()})
    return dict(counts={k: len(v) for k, v in groups.items()}, stats=stats, events=events,
                spots=spots, anchor_frames=int(anchor.sum()), shift=float(shift))
