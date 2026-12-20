"""Instrument-only pitch pass. Use a single estimate and a single stretch per pitched lane."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy import signal
from cover import audio, parts, pitch_choices, production as p, part_shift as shift


def energy(y, width):
    z = np.mean(y*y, axis=1)
    z = np.pad(z, (0, -len(z)%441)).reshape(-1,441).mean(1)
    return np.sqrt(gaussian_filter1d(z, width).clip(min=1e-14))


def contour(source, shifted, semitones):
    """Slow, linked stereo tonal corrections. Do not restore untransposed notes."""
    strength = min(1., abs(semitones)/6.)
    full, after = energy(source, 16), energy(shifted, 16)
    active = np.minimum(full, after)
    gate = np.clip((p.db(active/max(np.percentile(active,95),1.e-6))+35)/17,0,1)
    result = shifted.copy()
    stats = []
    for freq, cap, width in (((42,168), 1.65, 18), ((240,690), .72, 21), ((2900,7700), 1.05, 14)):
        lo,hi = freq
        orig = energy(p.filt(source, freq), width)
        part = p.filt(shifted, freq)
        moved = energy(part, width)
        # A missing band must remain empty. No subharmonic generator or exciter.
        floor = .026*full + 1.e-7
        diff = p.db((orig+floor)/(full+floor)) - p.db((moved+floor)/(after+floor))
        support = np.clip((p.db(moved/after)+34)/16, 0, 1)
        db = p.smooth(np.clip(diff*.44,-cap,cap)*gate*support*strength, 12)
        result += p.apply_frames(part, 10**(db/20)-1.)
        stats.append(dict(hz=[lo,hi], min_db=float(db.min()), max_db=float(db.max()),
                          mean_db=float(db.mean())))
        del part
    return result, stats


def articulation(x, y, steps):
    """Local 2 ms contrast restoration on the upper band without moving bass or kick."""
    filt = signal.butter(2, 1550., btype="highpass", fs=audio.SR, output="sos").astype("f")
    ref = shift._shape(signal.sosfiltfilt(filt,x,axis=0))
    edge = signal.sosfiltfilt(filt,y,axis=0).copy()
    actual = shift._shape(edge)
    accent = gaussian_filter1d(np.clip((maximum_filter1d(ref, 5)-2.)/5.,0.,1.),1.2)
    db = gaussian_filter1d(np.clip((ref-actual)*.68,-1.35,1.65)*accent, .8)
    db *= min(1., abs(steps)/5.)
    grid = (np.arange(len(db))+.5)*88
    gain = np.expm1(db*(np.log(10)/20))
    out = y.copy()
    for a in range(0,len(y),441000):
        b=min(a+441000, len(y))
        out[a:b] += edge[a:b]*np.interp(np.arange(a,b),grid,gain).astype("f")[:,None]
    return out, dict(limits_db=[float(db.min()), float(db.max())],
                     above_0_2_s=float(np.sum(abs(db)>.2)*88/audio.SR))


def transpose(x, semitones, *, device="cpu", mode="parts", report=None, model=None,
              progress=None, sources=None, control=None, engine=pitch_choices.DEFAULT):
    info = report if report is not None else {}
    # Use the previous engine unchanged, including phase locking, drum protection
    # and explicit fault handling. 'control' never enters another separation.
    y = parts.transpose(x,semitones,device=device,mode=mode,report=info,model=model,
                        progress=progress,sources=sources,engine=engine)
    if control is not None:
        control["reference"] = y
    if not semitones or not np.any(y) or len(y)<2048 or info["fallbacks"]:
        return y
    q, spectrum = contour(x,y,semitones)
    z, attack = articulation(x,q,semitones)
    del q
    # Keep the source Mid intact during width adjustment. No synthetic delays.
    z, side = parts.restore_image(x,z)
    z, gain = parts._match(y,z)
    if not np.isfinite(z).all() or z.shape!=x.shape or z.dtype!=np.float32:
        raise ValueError("乐器移调数值异常")
    info.update(instrument_detail=dict(contrast=attack, contour=spectrum, side_db=side,
                                      match_db=gain, sample_rate=audio.SR, time_shift_samples=0))
    return z
