"""Level-aware vocal EQ and ambience controls for the studio ensemble mix."""
import numpy as np
from scipy.signal import correlate

from cover import audio, fusion as h, production as p, transient11


# Catch unusually sharp peaks. The second compressor handles sustained vowels.
PEAK = transient11.Profile(above_top_db=5.1, crest_db=8., ratio=3., knee_db=2.4,
                           cap_db=2.2, lookahead_ms=2.4, release_ms=18.)


def ramp(x):
    return np.clip(x, 0., 1.)


def tune(x, params, analysis, cues):
    """Use 10 ms controls and zero-phase, parallel EQ. Never gate the voice."""
    level = h.envelope(x, 1.6)
    ref = max(float(np.percentile(level, 97)), .1*float(level.max()), 1.e-6)
    live = ramp((h.relative(level, ref)+38.)/14.)
    vowels = live*cues["voiced"]*(1.-.82*cues["keep"])
    top = p.filt(x, (6750., 13800.))
    ratio = h.relative(h.envelope(top, 1.2), np.maximum(level, .01*ref))
    clean = ramp((-ratio-12.)/11.)
    # Lift harmonics where the top is sparse. Keep unpitched air at unity,
    # reducing only very exposed hiss. Pro-DS still handles brief sibilants.
    sheen = p.smooth(1.65*vowels*clean*(1.-.36*cues["onset"]), 3.)
    hiss = p.smooth(1.65*live*ramp((ratio+14.)/10.)*(1.-.66*cues["keep"]), 1.25)
    result = x + p.apply_frames(top, 10**((sheen-hiss)/20.)-1.)
    del top
    # On a high note the fundamental can sit well above a conventional
    # low-mid bell. Move the emphasis up, without lifting room rumble.
    low = p.filt(x, (340., 1120.))
    low_ratio = h.relative(h.envelope(low, 4.), h.envelope(x, 4.))
    body = p.smooth(vowels*(.35+.70*cues["high"])*ramp((-low_ratio+.9)/4.), 4.)
    result += p.apply_frames(low, 10**(body/20.)-1.)
    del low
    mids = p.filt(x, (1190., 2420.))
    forward = h.relative(h.envelope(mids, 2.), level)
    clarity = p.smooth(.98*vowels*clean*ramp((-forward-3.)/9.), 2.5)
    result += p.apply_frames(mids, 10**(clarity/20.)-1.)
    del mids
    result = p.match(result, x, limit=1.2)
    analysis.update(air_lift_max_db=float(sheen.max()), hiss_cut_max_db=float(hiss.max()),
                    core_lift_max_db=float(body.max()), clarity_max_db=float(clarity.max()))
    params.update(delay_ms=round(min(42., params["delay_ms"]+7.), 1),
                  tail_s=round(np.clip(params["tail_s"]*.92, .95, 1.65).item(), 1))
    if params["compress"]:
        # Measure the signal actually entering the inserts. Quiet gaps and
        # isolated breaths must not bias the detector toward a lower threshold.
        lev = h.envelope(result, 1.5)
        usable = (lev > .11*ref) & (cues["voiced"] > .55)
        if usable.sum() < 25:
            usable = lev > .11*ref
        if usable.any():
            mid, loud = np.percentile(p.db(lev[usable]), [50, 87])
            target = np.clip(.52*mid+.48*loud-2.65, loud-5.2, loud-3.35)
            params["threshold_comp"] = round(float(np.clip(target, -53., -6.)), 1)
        params.update(attack_ms=round(float(np.clip(14.+.29*analysis["voiced_range_db"], 15., 22.)), 1),
                      release_ms=round(float(np.clip(.86*params["release_ms"], 72., 115.)), 1),
                      comp_limit_db=3.8, comp_mix=91., comp_knee=6.)
    return result


def echo_times(band):
    """Estimate a pulse from music only. If ambiguous, use short stereo taps."""
    env = h.envelope(band, .9)
    transients = np.maximum(np.diff(p.db(np.maximum(env, .035*env.max()))), 0.)
    times = [119, 169]
    if len(transients) < 600 or np.max(transients) < .05:
        return times
    transients -= transients.mean()
    corr = correlate(transients, transients, mode="full", method="fft")[len(transients)-1:]
    lag = int(np.argmax(corr[36:79]))+36
    if corr[lag] > max(1.e-6, .14*corr[0]):
        times = [round(2.5*lag), round(3.75*lag)]
    return times


def stereo_echo(x, times):
    out = np.zeros((len(x), 2), dtype="f")
    for c, ms in enumerate(times):
        n = round(ms*audio.SR/1000)
        if n < len(x):
            out[n:, c] = x[:-n]
    return out


def add_echo(x, fx, params, cues):
    times = params["echo_ms"]
    # Deliberately no feedback: keep consonants out of the next word.
    delay = fx.echo(x, times)
    duck = p.smooth(6.6*cues["word"]+2.4*cues["onset"]+1.2*cues["keep"], 4.)
    send = params["room"]*.63
    delay = h.normalize_return(p.filt(delay, (340., 4900.)), x, send)
    return p.apply_frames(delay, 10**(-duck/20.)), dict(
        ms=times, send=send, max_duck_db=float(duck.max()), feedback=0.)
