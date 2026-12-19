"""Pitch-only phrase cues on an unpadded, post-transposition 100 Hz timeline."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, uniform_filter1d


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def _ease(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3. - 2.*x)


def _arc(cents, voiced, release):
    """Treat short consonant gaps as part of the same phrase, never as notes."""
    n = len(voiced)
    t = np.arange(n, dtype=float)
    phase = t / max(n-1, 1)
    # Compare to the phrase centre, independent of key and guide loudness.
    # Normalized smoothing ignores missing pitch during consonants.
    centre = np.median(cents[voiced])
    density = gaussian_filter1d(voiced.astype(float), 15)
    contour = gaussian_filter1d((cents-centre)*voiced, 15) / np.maximum(density, 1.e-8)
    weight = _ease((voiced.sum()-10) / 50.)
    lift = .055*np.tanh(contour/400.)
    arc = .5 + weight*(-.055 + .215*np.sin(np.pi*phase)**2 + lift)
    # Keep the release local even when a line lasts several seconds.
    width = min(.35*n, 30.)*(.6+.4*release)
    tail = weight*min(release, 1.)*_ease(1. - (n-1-t)/width)
    return np.stack((phase, arc-.15*tail, tail), axis=1)


def _sustain(cents, vibrato):
    """Estimate sustained-note support within one uninterrupted voiced run."""
    permit = np.zeros_like(cents)
    delta = np.zeros_like(cents)
    if len(cents) < 35:
        return permit, delta
    # A 10 ms F0 derivative alone confuses vibrato with portamento. Measure
    # drift after smoothing while keeping an independent guard on abrupt jumps.
    trend = gaussian_filter1d(cents, 8., mode="nearest")
    drift = maximum_filter1d(trend, 23) - minimum_filter1d(trend, 23)
    steps = np.diff(cents, prepend=cents[0])
    jump = maximum_filter1d(np.abs(steps), 11)
    stable = _ease((26.-drift)/17.) * _ease((55.-jump)/25.)
    # Even a slow continuous slide has almost all its motion in one direction.
    slope = np.abs(uniform_filter1d(steps, 31))
    travel = uniform_filter1d(np.abs(steps), 31)
    stable *= 1. - _ease((slope-.08)/.12)*_ease((slope/(travel+1.e-8)-.55)/.35)
    for a,b in _runs(stable > .05):
        if b-a < 35:
            continue
        t = np.arange(b-a, dtype=float)
        onset = _ease((t-18.)/25.)
        offset = _ease((b-a-3.-t)/12.)
        permit[a:b] = onset*offset*stable[a:b]
        if vibrato == 0:
            continue
        # Keep the singer's vibrato phase. Dampen wide excursions gently and
        # introduce a small, gradually accelerating oscillation only on flat notes.
        note = cents[a:b]
        residual = gaussian_filter1d(note, 1.5) - trend[a:b]
        depth = np.sqrt(2.*gaussian_filter1d(residual**2, 10.))
        existing = -.32*residual*_ease((depth-22.)/26.)
        speed = 5.05 + .4*onset + .10*np.sin(t*.037)
        new = 10.*np.sin(2.*np.pi*np.cumsum(speed)/100.)*_ease((15.-depth)/12.)
        # Centre each note in log pitch, including a fractional final cycle.
        w = permit[a:b]
        change = existing + new
        change -= np.dot(w, change)/max(w.sum(), 1.e-10)
        change *= w*vibrato
        delta[a:b] = change * min(1., 18./max(np.max(np.abs(change)), 1.e-10))
    return permit, delta


def plan(hz, *, vibrato=1.0, release=1.0):
    """Return F0 and [progress, strength, release, sustain] in float32.

    Compute once before chunking. Both controls are in [0, 2]. Set vibrato
    to zero to keep the exact training pitch. Zero release removes the terminal
    taper from both the strength curve and the release channel. All unvoiced
    frames remain zero, even when a short gap is part of the same phrase.
    """
    f0 = np.asarray(hz, dtype=np.float32)
    if f0.ndim != 1 or not np.isfinite(f0).all() or np.any(f0 < 0):
        raise ValueError("乐句规划需要一维非负有限基频")
    if not (0 <= vibrato <= 2 and 0 <= release <= 2):
        raise ValueError("颤音和收尾强度须在 0 至 2 之间")
    output = f0.copy()
    cues = np.zeros((len(f0), 4), dtype=np.float32)
    voiced = f0 > 0
    spans = _runs(voiced)
    if not len(spans):
        return output, cues
    cents = np.zeros(len(f0))
    cents[voiced] = 1200.*np.log2(f0[voiced].astype(float)/220.)
    # A gap >= 240 ms resets phrase progress. Even much shorter gaps reset
    # vibrato, protecting vowel attacks on both sides of a consonant.
    cuts = np.flatnonzero(spans[1:,0] - spans[:-1,1] >= 24) + 1
    for phrase in np.split(spans, cuts):
        a,b = phrase[0,0], phrase[-1,1]
        cues[a:b,:3] = _arc(cents[a:b], voiced[a:b], release)
    cues[~voiced] = 0
    for a,b in spans:
        if b-a < 35:
            continue
        permit, delta = _sustain(cents[a:b], vibrato)
        cues[a:b,3] = permit
        if vibrato:
            output[a:b] = f0[a:b] * np.exp2(delta/1200.)
    return output, cues
