"""Restore weak, sustained high notes only after checking the generated dry waveform."""

import numpy as np
from scipy.ndimage import gaussian_filter1d as blur, maximum_filter1d as maxf, minimum_filter1d as minf
from cover.body24 import bands, ramp, power_db

HOP = 441
CEILING = 0.965


def compensate(dry, reference, target, *, strength=1.0):
    """Return a separate mono render. Use only a slow energy reading from the guide.
    target is the actual 10 ms singing pitch after transposition, zero on unvoiced frames.
    No spectral colour, waveform samples or oscillator from the guide are used.
    """
    x = np.asarray(dry, dtype=np.float32)
    y = np.asarray(reference, dtype=np.float32)
    h = np.asarray(target, dtype=np.float32)
    n = (len(x) + HOP - 1) // HOP
    if (
        h.ndim != 1
        or x.ndim != 1
        or y.ndim not in (1, 2)
        or len(y) != len(x)
        or abs(len(h) - n) > 2
        or not all(np.isfinite(v).all() for v in (x, h, y))
        or n < 1
        or np.any(h < 0.0)
        or not 0.0 <= strength <= 1.0
    ):
        raise ValueError("目标音高或音轨无效")
    h = np.pad(h[:n], (0, max(0, n - len(h)))).astype("f")
    high = (h > 950.0) & (h < 1650.0)

    def untouched():
        return x.copy(), dict(affected=0, peak=0.0, root=0.0, mean=0.0)

    if not strength or high.sum() < 6 or n < 31 or not np.any(x) or not np.any(y):
        return untouched()

    def frames(w):
        return np.pad(w, (0, n * HOP - len(w))).reshape(n, HOP)

    def level(a):
        return power_db(blur(np.mean(frames(a) ** 2, axis=1), 2.4))

    guide = level(y if y.ndim == 1 else y.mean(1))
    voice = level(x)
    clear = (h > 160.0) & (h < 950.0)
    if clear.sum() < 44:
        return untouched()
    clear &= (guide > np.percentile(guide[clear], 91) - 23.0) & (
        voice > np.percentile(voice[clear], 91) - 23.0
    )
    if clear.sum() < 40:
        return untouched()
    guide -= np.median(guide[clear])
    voice -= np.median(voice[clear])
    p, root = bands(x, h, 44100, True)
    share = power_db(blur(p[1], 1.0) / blur(p[0], 1.0).clip(1.0e-11))
    fizz = power_db(blur(p[2], 1.0) / blur(p[0], 1.0).clip(1.0e-11))
    # A guide can contain a shout. Use it to indicate a shortfall only.
    target_level = np.clip(0.90 * blur(guide, 4.2), -12.0, 4.2)
    need = blur(target_level - voice, 2.2)
    ratio = ramp((h - 950.0) / 125.0) * ramp((1650.0 - h) / 180.0)
    alive = ramp((guide + 18.0) / 11.0) * ramp((voice + 21.0) / 10.0)
    clean = ramp((share + 14.0) / 8.0) * ramp((-fizz - 3.0) / 9.0)
    # Do not bridge a consonant, hard octave transition or silence.
    f = np.log2(h.clip(100, 1900))
    jump = maxf(f, 3) - minf(f, 3)
    intact = high & (jump < 0.20) & (share > -15.0) & (fizz < -3.0) & (voice > -21.0) & (guide > -18.0)
    fade = minf(intact.astype("f"), 3)
    # Preserve the consonant and the early vowel as a unit. Otherwise lifting
    # the vowel alone reduces perceived consonant contrast at a phrase onset.
    j = np.arange(n)
    opening = (h < 185.0) | (voice < -21.0) | (guide < -21.0) | ((fizz > -5.0) & (share < -10.0))
    age = j - np.maximum.accumulate(np.where(opening, j, -1))
    settled = ramp((age - 18.0) / 9.0)
    gate = blur(ratio * alive * clean * fade, 1.8) * fade * settled
    # Keep the existing level ratio around H1 when it is already dominant.
    # The optional second term reuses only this singer's in-phase existing H1.
    limit = 4.35
    common = blur(np.clip(0.95 * (need - 0.18), 0.0, limit), 1.7) * gate * strength
    fundamental = (
        blur(0.62 * (-share - 0.65).clip(0.0, 2.8) * ramp((need + 0.5) / 2.5), 1.6) * gate * strength
    )
    # Account for the worst possible coherent addition and interpolation
    # over adjacent frames. No clipping or whole-track normalisation.
    possible = np.abs(x) + np.abs(root) * np.float32(10 ** (1.75 / 20) - 1.0)
    room = np.maximum(
        0.0, 20.0 * np.log10(CEILING / maxf(np.max(frames(possible), axis=1), 5).clip(1.0e-8))
    )
    room = room.clip(0.0, 6.2)
    common = np.minimum(common, room)
    fundamental *= ramp(room / 1.1)
    fundamental = np.minimum(fundamental, 6.1 - common)
    changes = common + fundamental
    applied = changes > 0.05
    if not applied.any():
        return untouched()
    grid = (np.arange(n) + 0.5) * HOP
    volume = 10.0 ** (common / 20.0)
    lift = 10.0 ** (fundamental / 20.0) - 1.0
    out = x.copy()
    # Isolate active regions. Exact numerical bypass everywhere else.
    cuts = np.flatnonzero(changes > 0)
    for group in np.split(cuts, np.flatnonzero(np.diff(cuts) > 3) + 1):
        j = max(0, (group[0] - 1) * HOP)
        k = min(len(x), (group[-1] + 2) * HOP)
        i = np.arange(j, k)
        out[j:k] = (x[j:k] + root[j:k] * np.interp(i, grid, lift).astype("f")) * np.interp(
            i, grid, volume
        ).astype("f")
    assert np.isfinite(out).all() and np.max(abs(out)) <= max(np.max(abs(x)), CEILING) + 2.0e-6
    assert np.array_equal(frames(out)[~high], frames(x)[~high])
    return out, dict(
        affected=int(applied.sum()),
        peak=float(changes.max()),
        root=float(fundamental.max()),
        mean=float(changes[applied].mean()),
        max_level=float(common.max()),
    )
