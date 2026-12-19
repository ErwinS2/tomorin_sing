"""CPU-only grain diagnostics. These are listening cues, not quality scores.

Reference masks separate sustained notes from voiced/unvoiced transitions.
Only compare like-for-like frames. Missing output is reported separately and
cannot count as a clean frame. Nonperiodic energy can include natural breath.
"""
import numpy as np
from scipy.fft import rfft
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d, map_coordinates
from scipy.signal import butter, sosfiltfilt

from cover import audio
from training import harmonic_metrics as hm

SR, HOP = hm.SR, hm.HOP


def _pitch(x):
    return hm.praat(audio.resample(x, SR, 16000))


def _transient(x, rms):
    """Peak in 4–14 kHz relative to neighboring peaks and broadband level."""
    filt = butter(4, (4000, 14000), btype="bandpass", fs=SR, output="sos")
    peak = abs(sosfiltfilt(filt, x)).reshape(-1, HOP).max(axis=1)
    floor = np.maximum(median_filter(peak, 9), .02 * median_filter(rms, 9))
    return np.maximum(0, 20*np.log10((peak + 1e-10)/(floor + 1e-10)))


def _periodic(x, hz, valid):
    """Warp to cycles of the measured pitch, including glides and vibrato.

    A six-cycle Hann FFT places harmonics six bins apart. Their main lobes
    occupy the center and adjacent bins. The three bins in between estimate
    nonperiodic energy. All ratios use local energy, not raw sound pressure.
    """
    n = len(hz)
    shape = np.zeros((n, 8))
    noise, share = np.full(n, -80.), np.full(n, -80.)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return noise.copy(), noise, share
    t = np.arange(n)
    f = np.interp(t, indices, hz[indices])
    phase = np.r_[0., np.cumsum((f[:-1]+f[1:])*.005)]
    inverse = PchipInterpolator(phase, t * HOP)
    # 640 samples/cycle covers the original Nyquist frequency even at 75 Hz.
    offsets = np.arange(-1920, 1920)/640
    win = np.hanning(len(offsets)+1)[:-1]
    bins = np.arange(810)  # covers 10 kHz at the lowest accepted fundamental
    partial = 6*np.arange(1, 9)[:, None] + [-1, 0, 1]
    between = (bins % 6 >= 2) & (bins % 6 <= 4)
    for start in range(0, len(indices), 128):
        i = indices[start:start+128]
        pos = inverse(phase[i, None] + offsets)
        cycle = map_coordinates(x, [pos], order=3, mode="reflect")
        p = abs(rfft(cycle * win))**2
        h = p[:, partial].sum(2)
        shape[i] = h / np.maximum(h.sum(1, keepdims=True), 1e-20)
        freq = hz[i, None] * bins / 6
        band = (freq >= 4000) & (freq < 10000)
        gaps = band & between
        # Correct for the fraction of the high band sampled between partials.
        total = np.maximum(p[:, 1:].sum(1), 1e-20)
        power = p[:, :len(bins)]
        hf = (power * band).sum(1)
        residual = (power * gaps).sum(1) * band.sum(1)/gaps.sum(1)
        noise[i] = 10*np.log10(np.maximum(residual/total, 1e-8))
        share[i] = 10*np.log10(np.maximum(hf/total, 1e-8))
    # Remove a linear trend in the relative levels of the first 8 partials.
    db = 10*np.log10(np.maximum(shape, 1e-4))
    err = db - .5*(np.roll(db, 2, axis=0) + np.roll(db, -2, axis=0))
    wobble = np.sqrt((shape*err**2).sum(1))
    return wobble, noise, share


def _matched(region, support):
    """Common denominator. A substantially missing version has no statistics."""
    good = {k: region & mask for k, mask in support.items()}
    usable = [m for m in good.values() if m.sum() >= max(10, .75*region.sum())]
    shared = np.logical_and.reduce(usable) if usable else np.zeros_like(region)
    return {k: shared if m.sum() >= max(10, .75*region.sum()) else np.zeros_like(region)
            for k, m in good.items()}


def _spots(regions, events):
    """Locate A outliers first, then measure D at the same time, in either direction."""
    candidates = []
    for name, (metric, mask, threshold) in events.items():
        base = metric["A"]
        usable = mask["A"]
        if usable.sum() < 10:
            continue
        q50, q90 = np.percentile(base[usable], [50, 90])
        strength = (base-q50) / max(q90-q50, .2 if name == "wobble" else 1.)
        peaks = (base == maximum_filter1d(base, 5)) & usable & (base > threshold) & (strength >= 1)
        candidates.extend((float(strength[i]), int(i), name) for i in np.flatnonzero(peaks))
    points = []
    for _, i, name in sorted(candidates, reverse=True):
        if any(abs(i-round(p["event_s"]*100)) < 150 for p in points):
            continue
        metric, mask, _ = events[name]
        region = "stable" if regions["stable"][i] else "boundary"
        around = slice(i-1, i+2)
        a = float(metric["A"][i])
        d = (float(metric["D"][around][mask["D"][around]].max())
             if mask["D"][i] else None)
        start = np.clip(i-20, 0, len(mask["A"])-40)
        points.append(dict(offset_s=int(start)/100, duration_s=.4, event_s=i/100,
                           metric=name, region=region, A_db=round(a, 3),
                           D_db=round(d, 3) if d is not None else None,
                           change_db=round(d-a, 3) if d is not None else None))
        if len(points) == 3:
            break
    return points


def analyze(guide, waves, step=5):
    result = hm.analyze(guide, waves, step)
    result["harmonic_review"] = result["review"]
    x = hm._mono(guide, 24)[hm.CORE]
    f0, rms = _pitch(x), audio.rms10(x)
    anchor = np.percentile(rms, 97)
    active = (f0 > 75) & (rms > .05*anchor)
    interior = np.ones(len(f0), bool)
    interior[:10] = interior[-10:] = False
    core = minimum_filter1d(active, 9)
    edge = maximum_filter1d(active, 9) & ~core
    # Avoid counting wide note jumps or near-silent tails as a sustained note.
    smooth = maximum_filter1d(f0, 5) < minimum_filter1d(f0, 5)*2**(1.5/12)
    stable = interior & core & smooth & (rms > .08*anchor)
    boundary = interior & edge & (rms > .03*anchor)
    regions = dict(stable=stable, boundary=boundary)
    guide_spike = maximum_filter1d(_transient(x, rms), 3)
    loud, voiced, spikes, wobble, noise, share = {}, {}, {}, {}, {}, {}
    for k in hm.KEYS:
        y = hm._mono(waves[k+"_dry"], 16)
        hz, amp = _pitch(y), audio.rms10(y)
        loud[k] = amp > max(1e-4, .02*np.percentile(amp, 97))
        # Discount an attack already present in the guide within 10 ms.
        spikes[k] = np.maximum(_transient(y, amp) - guide_spike, 0.)
        cents = 1200*np.log2(np.maximum(hz, 1)/np.maximum(f0, 1)) - step*100
        good = interior & loud[k] & (hz > 75) & (abs(cents) <= 60)
        voiced[k] = minimum_filter1d(good, 5)
        wobble[k], noise[k], share[k] = _periodic(y, hz, good)

    periodic = _matched(stable, voiced)
    rows = {k: {} for k in hm.KEYS}
    for region, ref in regions.items():
        common = _matched(ref, loud)
        for k in hm.KEYS:
            mask = common[k]
            burst = (spikes[k] >= 9.) & mask
            info = dict(reference_s=int(ref.sum())/100, scored_s=int(mask.sum())/100,
                        dropout_s=int((ref & ~loud[k]).sum())/100,
                        transient_p99_db=hm._stat(spikes[k], mask, 99),
                        transient_events=(int(np.sum(np.diff(burst.astype(int), prepend=0) > 0))
                                          if mask.sum() >= 10 else None))
            if region == "stable":
                m = periodic[k]
                info.update(periodic_s=int(m.sum())/100,
                            harmonic_wobble_p90_db=hm._stat(wobble[k], m, 90),
                            hf_nonperiodic_db=hm._stat(noise[k], m),
                            hf_share_db=hm._stat(share[k], m))
            rows[k][region] = info
    result["grain"] = rows
    result["review"] = _spots(regions, {
        "transient": (spikes, {k: (stable | boundary) & loud[k] for k in hm.KEYS}, 6.),
        "wobble": (wobble, {k: stable & voiced[k] for k in hm.KEYS}, .35),
        "hf_nonperiodic": (noise, {k: stable & voiced[k] for k in hm.KEYS}, -55.),
    })
    return result
