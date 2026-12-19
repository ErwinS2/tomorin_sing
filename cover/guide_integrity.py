"""Recover a lost RVC guide without changing the stereo stem used for subtraction.

The saved dereverb stem is an input, never a place to cache a repaired take. The
optional caller-supplied retry runs the last separator only, once per chosen side.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d


_SR = 44100
_HOP = _SR // 100


def _validate(x, shape):
    if (not isinstance(x, np.ndarray) or x.shape != shape or x.dtype.kind != "f"
            or not np.isfinite(x).all()):
        raise ValueError("导唱完整性检查需要等长、有限的双声道浮点分轨")


@dataclass
class _Track:
    rms: np.ndarray
    hz: np.ndarray

    def summary(self):
        voiced = (self.hz > 0) & (self.rms > max(.0001, .05*np.percentile(self.rms, 97)))
        return dict(rms=float(np.sqrt(np.mean(self.rms**2))),
                    voiced_s=float(voiced.sum()/100),
                    p50=float(np.median(self.hz[voiced])) if voiced.any() else 0.)


def _probe(mono):
    """Use CPU pitch as independent evidence, without changing the RVC pitch track."""
    import parselmouth
    import soxr

    n = (len(mono)+_HOP-1)//_HOP
    frames = np.pad(mono, (0, n*_HOP-len(mono))).reshape(n, _HOP)
    rms = np.sqrt(np.einsum("ij,ij->i", frames, frames, dtype=np.float64)/_HOP)
    hz = np.zeros(n)
    if n >= 10 and rms.max() > .0001:
        pcm = soxr.resample(mono, _SR, 16000)
        pitch = parselmouth.Sound(pcm, sampling_frequency=16000).to_pitch_ac(
            time_step=.01, pitch_floor=75., pitch_ceiling=1050.)
        idx = np.rint(((np.arange(n)+.5)*.01-pitch.x1)/pitch.dx).astype(int)
        valid = (idx >= 0) & (idx < pitch.nx)
        hz[valid] = pitch.selected_array["frequency"][idx[valid]]
    return _Track(rms, hz)


def _count(mask):
    return np.rint(61*uniform_filter1d(mask.astype(float), 61, mode="constant"))


def _damage(sides, dry):
    """Require sustained voiced evidence in at least one source channel.

    A short consonant or a quiet reverb tail is not a dropout. Independently
    check both sides since even the wet stem may cancel when downmixed.
    """
    rms = np.stack([t.rms for t in sides])
    floor = max(.0002, .05*np.percentile(rms.max(0), 97), .01*rms.max())
    voiced = np.stack([t.hz > 0 for t in sides]) & (rms >= floor)
    energy = rms*voiced
    ref = energy.max(0)
    active = ref > 0
    collapse = active & (dry.rms < .12*ref)
    lost = active & (dry.hz == 0)
    lost_count = _count(lost)
    # Require more evidence for lost periodicity alone than for missing audio.
    hit = ((collapse & (_count(collapse) >= 25)) |
           (lost & (lost_count >= 45) & (lost_count >= .9*_count(active))))
    # When the entire guide disappeared, avoid switching back to a broken
    # signal between syllables. Never expand across a surviving voiced section.
    whole = (not (active & ~lost & ~collapse).any()
             and np.linalg.norm(dry.rms) < .12*np.linalg.norm(ref))
    if whole:
        # Two phrases panned to opposite sides cannot share one retry.
        side = np.argmax(np.sum(energy**2 * hit, axis=1))
        whole = not (_count(hit & ~voiced[side]) >= 25).any()
    return energy, hit, whole


def _regions(hit, whole):
    # Merge adjacent gaps and include nearby consonants. Do not splice per frame.
    ids = np.flatnonzero(hit)
    if len(ids) < 25:
        return
    if whole:
        yield 0, len(hit)
        return
    for cluster in np.split(ids, np.flatnonzero(np.diff(ids) > 26)+1):
        if len(cluster) >= 25:
            yield max(0, int(cluster[0])-10), min(len(hit), int(cluster[-1])+11)


def _possible_tail(ref, wet, raw, ids):
    """A quiet, steady copy of the previous loud note can be room decay.

    Leave such ambiguous intervals untouched. A complete loss, a different
    note, a moving melody or clear stereo cancellation still gets a retry.
    """
    if len(ids) < 25 or ids[-1]-ids[0] >= 150:
        return None
    past = np.arange(max(0, ids[0]-90), ids[0])
    past = past[(raw.hz[past] > 0) & (raw.rms[past] >= .33*ref.rms[past])]
    if len(past) < 20 or np.median(wet.rms[ids]/ref.rms[ids]) < .33:
        return None
    hz = np.median(ref.hz[ids])
    previous = past[np.abs(1200*np.log2(raw.hz[past]/hz)) <= 50]
    if len(previous) < 15:
        return None
    steady = np.mean(np.abs(1200*np.log2(ref.hz[ids]/hz)) <= 50)
    drop = 20*np.log10(np.percentile(ref.rms[previous], 75)/np.median(ref.rms[ids]))
    if steady < .85 or drop < 10:
        return None
    return dict(hz=float(hz), level_drop_db=float(drop), steady_fraction=float(steady),
                previous_matching_frames=int(len(previous)))


def _splice(out, candidate, start, stop):
    """20 ms raised-cosine joins at interior boundaries only."""
    n = min(round(.02*_SR), (stop-start)//2)
    ramp = (.5-.5*np.cos(np.linspace(0., np.pi, n))).astype(out.dtype)[:, None]
    dest = out[start:stop]
    src = candidate[start:stop]
    if start:
        dest[:n] += ramp*(src[:n]-dest[:n])
    if stop < len(out):
        dest[-n:] += ramp[::-1]*(src[-n:]-dest[-n:])
    lo, hi = n if start else 0, len(dest)-n if stop < len(out) else len(dest)
    dest[lo:hi] = src[lo:hi]


def recover(lead, dry, *, retry=None, sr=_SR):
    """Return (guide, JSON-compatible evidence). A clean input is returned as-is.

    retry takes a fresh stereo copy of one side of the pre-dereverb lead. A
    failed quality check falls back to that side without dereverb. Cancellation,
    hardware and thermal errors must remain visible to the caller.
    """
    if sr != _SR or not isinstance(lead, np.ndarray) or lead.ndim != 2 or not len(lead):
        raise ValueError("需要非空 44.1 kHz 立体声主唱")
    _validate(lead, (len(lead), 2))
    _validate(dry, lead.shape)
    wet = _probe(lead.mean(1))
    raw = _probe(dry.mean(1))
    sides = [_probe(lead[:, i]) for i in (0, 1)]
    power, hit, whole = _damage(sides, raw)
    log = dict(version=2, changed=False, choice="original", lead=wet.summary(),
               channels=[t.summary() for t in sides], raw=raw.summary(), retries=[], regions=[],
               possible_tails=[])
    log["final"] = log["raw"]
    regions = list(_regions(hit, whole))
    if not regions:
        return dry, log

    out = None
    cache = {}
    for a, b in regions:
        sel = slice(a, b)
        scores = np.sum(power[:, sel]**2*hit[sel], axis=1)
        channel = int(np.argmax(scores))
        ref = sides[channel]
        test = hit[sel] & (power[channel, sel] > 0)
        tail = None if whole else _possible_tail(ref, wet, raw, np.flatnonzero(test) + a)
        if tail is not None:
            log["possible_tails"].append(dict(start_s=a/100, end_s=b/100, channel=channel, **tail))
            continue
        if out is None:
            out = dry.copy()
        if channel not in cache and retry is not None:
            event = dict(channel=channel)
            log["retries"].append(event)
            try:
                wave = retry(np.repeat(lead[:, channel:channel+1], 2, axis=1))
                _validate(wave, dry.shape)
                probe = _probe(wave.mean(1))
                cache[channel] = wave, probe
                event["result"] = probe.summary()
            except (ValueError, OSError, FloatingPointError) as exc:
                cache[channel] = None
                event["error"] = type(exc).__name__
        candidate = lead[:, channel:channel+1]
        choice = "single_channel_lead"
        support = None
        if cache.get(channel) is not None:
            wave, probe = cache[channel]
            level = probe.rms[sel]
            pitch = probe.hz[sel]
            good = ((level > .25*ref.rms[sel]) & (level < 3.*ref.rms[sel]) &
                    (pitch > .9*ref.hz[sel]) & (pitch < ref.hz[sel]/.9))
            support = float(good[test].mean())
            # A good average can mask another sustained dropout within the retry.
            missing = test & ((level < .12*ref.rms[sel]) | (pitch == 0))
            if support >= .65 and not (_count(missing) >= 25).any():
                choice = "single_channel_dereverb"
                candidate = wave
        start, stop = a*_HOP, min(len(out), b*_HOP)
        _splice(out, candidate, start, stop)
        log["regions"].append(dict(start_s=start/_SR, end_s=stop/_SR,
                                   damaged_frames=int(hit[sel].sum()), channel=channel,
                                   choice=choice, retry_support=support))
    if out is None:
        return dry, log
    choices = {r["choice"] for r in log["regions"]}
    log.update(changed=True, choice=choices.pop() if len(choices) == 1 else "mixed",
               final=_probe(out.mean(1)).summary())
    return out, log
