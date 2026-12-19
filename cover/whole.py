"""Full-song mix with phrase balance, centre masking and depth on floating-point stems.

All level controls operate at 100 Hz. Only measured level differences are
transferred from the original vocal. Never use the mastered mix as input.
"""
from copy import deepcopy

import numpy as np
from scipy.ndimage import maximum_filter1d

from cover import audio, fusion as h, production as p


def _anchor(level):
    return max(float(np.percentile(level, 97)), .12 * float(level.max()), 1.e-5)


def _range(x):
    return [round(float(v), 4) for v in np.percentile(x, [0, 50, 100])]


def _median(values, valid, radius=400):
    """Robust 8 s window, evaluated every quarter second, including edges."""
    ticks = np.arange(0, len(values), 25)
    control = np.zeros(len(ticks), "f")
    for i, t in enumerate(ticks):
        sl = slice(max(0, t - radius), t + radius + 1)
        data = values[sl][valid[sl]]
        if len(data) >= 25:
            control[i] = np.median(data) * min(1., (len(data)-25)/65.)
    return p.smooth(np.interp(np.arange(len(values)), ticks, control), 43)


def _levels(x):
    # Discount sub-bass and cymbals which vary greatly across arrangements.
    return h.envelope(p.filt(x, (170, 5400)), 21)


def perspective(direct, back, guide, song, lead):
    v, b = _levels(direct), _levels(back)
    g = h.envelope(guide, 18)
    active = ((v > .10*_anchor(v)) & (g > .085*_anchor(g))
              & (b > .065*_anchor(b)))
    gap = h.relative(v, b)
    # In a sparse arrangement, keep an intentional vocal lead. Restrict
    # intervention to extreme gaps and differences from the source balance.
    extreme = np.clip(gap-5., 0., 6.) - np.clip(-4.-gap, 0., 5.)
    room_bias = _median(extreme, active)
    ref = np.zeros_like(v)
    valid = np.zeros_like(active)
    if lead is not None:
        orig, music = _levels(lead), _levels(song-lead)
        valid = active & (orig > .09*_anchor(orig)) & (music > .065*_anchor(music))
        spread = h.relative(h.envelope(.5*(lead[:, 0]-lead[:, 1]), 21),
                            h.envelope(lead, 21))
        trust = np.clip((-spread-4.)/7., .2, 1.)
        ref = trust * (h.relative(orig, music)-gap).clip(-4., 4.)
    # Scale the original's influence down on wide or doubled passages. Keep
    # long-term and phrase controls separate from syllable-scale actions.
    long = (.32*_median(ref, valid) - .16*room_bias).clip(-1.15, .95)
    local = p.smooth(ref*valid*.14 - extreme*active*.07, 49).clip(-.52, .44)
    gate = p.smooth(maximum_filter1d(active.astype("f"), 31), 19)
    ride = (long*gate + local).clip(-1.5, 1.2)
    depth = (.33*room_bias - .42*long).clip(-1., 1.6)*gate
    return ride, depth, active, dict(
        active_s=round(int(active.sum())/100, 2),
        reference_s=round(int(valid.sum())/100, 2),
        ride_db=_range(ride), ride_active_db=_range(ride[active]) if active.any() else None,
        window_s=8, midrange_hz=[170, 5400])


def spacing(direct, back, active):
    """Leave sides, sub-bass and treble alone. No broadband sidechain."""
    mid = back.mean(1)
    v, b = h.envelope(direct, 6), h.envelope(mid, 6)
    playing = p.smooth(active.astype("f"), 8)
    # Keep drum hits and the start of picked notes from driving the control.
    attack = np.clip((h.relative(h.envelope(mid, 1.5), b)-2.)/6., 0., 1.)
    support = np.clip((h.relative(v, _anchor(v))+28.)/15., 0., 1.) * playing
    out = back.copy()
    settings = []
    for lo, hi, target, cap in ((310, 840, 1., .85), (1550, 3650, 3., .60)):
        part = p.filt(mid, (lo, hi))
        m = h.envelope(part, 8)
        s = h.envelope(p.filt(direct, (lo, hi)), 8)
        evidence = (np.clip((h.relative(s, v)+24.)/12., 0., 1.)
                    * np.clip((h.relative(m, b)+26.)/14., 0., 1.))
        # If the singer already dominates, relax some of the vocal mix's centre cut in
        # the presence region. Never raise the full band or the stereo sides.
        change = np.clip(.125*(h.relative(s, m)-target), -cap, .45 if lo > 1000 else 0.)
        db = p.smooth(change*support*evidence, 11) * (1.-.85*p.smooth(attack, 2))
        out += p.apply_frames(part, 10**(db/20)-1.)[:, None]
        settings.append(dict(hz=[lo, hi], mid_db=_range(db)))
    return out, settings


def space_gain(direct, ride, depth, active):
    """Reuse both existing reverb returns as a single stereo bus. Follow the
    previous phrase into rests, but leave the next onset clear."""
    v = h.envelope(direct, 2.5)
    word = np.clip((h.relative(v, _anchor(v))+27.)/16., 0., 1.)
    word = p.smooth(maximum_filter1d(word, 9), 5.)
    # Recent vocal support, decaying over a gap. A future phrase must not
    # create a reverb swell at the end of a long instrumental passage.
    history = np.zeros_like(word)
    prev = 0.
    for i, voiced in enumerate(word):
        prev = max(float(voiced), prev*.988)
        history[i] = prev
    near = p.smooth(maximum_filter1d(active.astype("f"), 81, origin=40), 12)
    return p.smooth((.7*ride + depth) + near*(3.3*history*(1.-word) - 1.35*word), 4).clip(-3., 3.5)


def finish(song, guide, lead, wet, direct, back, production, vocal_db, room):
    """Use only the 32-bit stems before the constant output gain.

    The 05 stem excludes the user's vocal trim, 06 includes it. This keeps
    06 minus trimmed 05 a stereo effects return in the FL Studio export.
    """
    ride, depth, active, stats = perspective(direct, back, guide, song, lead)
    factor = np.float32(audio.gain(vocal_db))
    dry = p.apply_frames(direct, 10**(ride/20))
    music, stats["centre"] = spacing(dry, back, active)
    vocal = np.repeat((dry*factor)[:, None], 2, axis=1)
    if room:
        ambience = wet - (direct*factor)[:, None]
        space = space_gain(direct, ride, depth, active)
        vocal += p.apply_frames(ambience, 10**(space/20))
        stats["return_db"] = _range(space)
    else:
        stats["return_db"] = None
    mix, metrics = p.master(song, music, vocal)
    metrics["production"] = deepcopy(production)
    metrics["production"]["whole"] = stats
    return mix, vocal, dry, music, metrics


def render(song, band, dry, guide, hz, steps, vocal_db, room, *, compress=False,
           mode="whole", original_lead=None):
    if mode != "whole":
        raise ValueError("需要整曲混音模式")
    _, wet, direct, back, metrics = h.render(
        song, band, dry, guide, hz, steps, vocal_db, room, compress=compress,
        original_lead=original_lead)
    del _
    return finish(song, guide, original_lead, wet, direct, back,
                  metrics["production"], vocal_db, room)
