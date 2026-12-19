"""Mild upward compression of voiced syllables after audio.ride_voice."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, maximum_filter1d

from .audio import SR

HOP = SR // 100
MAX_BOOST_DB = 2.5


def _envelope(dry, f0):
    frames = np.pad(dry, (0, -len(dry) % HOP)).reshape(-1, HOP)
    power = np.mean(frames * frames, axis=1)
    voiced = (f0 >= 70) & (f0 <= 1000)
    if voiced.sum() < 20:
        return np.zeros(len(frames), dtype="f")
    anchor = np.percentile(power[voiced], 90)
    if anchor < 1e-8:
        return np.zeros(len(frames), dtype="f")

    # High derivative energy marks hiss and many consonants, even if the
    # source pitch tracker kept a note through a noisy transition.
    roughness = np.mean(np.diff(frames, axis=1) ** 2, axis=1) / (power + 1e-12)
    voiced &= (power > .003 * anchor) & (roughness < .40)
    # Zero exactly on the first and last 10 ms frame of each region. Linear
    # interpolation between frame centres then cannot spill into rejected frames.
    distance = distance_transform_edt(np.pad(voiced, 1))[1:-1]
    taper = .5 - .5 * np.cos(np.pi * np.clip((distance - 1) / 4, 0, 1))

    def deficit(width):
        smooth = gaussian_filter1d(power, width)
        return 10 * np.log10(anchor / (smooth + 1e-12))

    # Blend syllable and phrase dynamics. Strong notes and breaths get no lift.
    depth = .7 * deficit(5) + .3 * deficit(16)
    lift = gaussian_filter1d(np.clip(.42 * (depth - 3), 0, MAX_BOOST_DB), 2.5)
    noise_gate = np.clip((10 * np.log10((power + 1e-12) / anchor) + 25) / 9, 0, 1)
    gain_db = lift * taper * gaussian_filter1d(noise_gate, 2)
    # Use both adjacent peaks when interpolating. If an existing floating-point
    # sample is already above the ceiling, leave it as it was.
    peak = maximum_filter1d(np.max(np.abs(frames), axis=1), 5)
    room_db = np.maximum(0, 20 * np.log10(.97 / (peak + 1e-12)))
    return np.minimum(gain_db, room_db)


def lift_voice(dry, f0, *, enabled=False):
    """Lift quiet vowels in mono 44.1 kHz dry audio, using original 10 ms F0."""
    if not enabled:
        return dry
    dry, f0 = np.asarray(dry, dtype="f"), np.asarray(f0)
    n = (len(dry) + HOP - 1) // HOP if dry.ndim == 1 else 0
    # Rounding to 16 kHz can drop the last 44.1 kHz sample, then
    # voice.analyze pads to an even number of 10 ms frames.
    if n > 1 and f0.ndim == 1 and len(dry) % (2 * HOP) == 1 and len(f0) == n - 1:
        f0 = np.pad(f0, (0, 1))
    if not n or f0.ndim != 1 or not n <= len(f0) <= n + 1:
        raise ValueError("需提供 44.1 kHz 单声道干声和对应的每 10 毫秒原始音高。")
    if not np.isfinite(dry).all() or not np.isfinite(f0).all():
        raise ValueError("干声或音高含非有限值。")
    db = _envelope(dry, f0[:n])
    if not np.any(db):
        return dry
    out = dry.copy()
    grid = (np.arange(n) + .5) * HOP
    multiplier = 10 ** (db / 20)
    for start in range(0, len(out), SR * 10):
        end = min(start + SR * 10, len(out))
        out[start:end] *= np.interp(np.arange(start, end), grid, multiplier).astype("f")
    return out
