"""Conservative pitch-gap repair and consonant protection on a 16 kHz guide.

Run before transposition. All arrays refer to the original 10 ms grid. No
waveform from the source singer is mixed into the synthesized output.
"""
from __future__ import annotations

import numpy as np

SR = 16000
HOP = SR // 100


def _frames(x, f0):
    samples = np.asarray(x, dtype=np.float32)
    pitch = np.asarray(f0)
    if (samples.ndim != 1 or pitch.ndim != 1 or not pitch.size
            or samples.size != HOP * pitch.size):
        raise ValueError("16 kHz 导唱和每 10 毫秒一帧的基频长度不符")
    if (not np.isfinite(samples).all() or not np.isfinite(pitch).all()
            or np.any(pitch < 0)):
        raise ValueError("导唱或基频包含无效值")
    frames = samples.reshape(-1, HOP)
    levels = np.sqrt(np.mean(frames * frames, axis=1))
    return frames, pitch, levels, max(float(np.percentile(levels, 97)), 1e-5)


def _periodic(block, hz):
    """Require periodicity inside the hole itself, without borrowing either vowel."""
    y = block.ravel().astype(np.float64)
    t = np.arange(len(y))
    period = SR / hz

    def similarity(lag, frame=None):
        # A fractional lag avoids rounding a 700 Hz note by tens of cents.
        idx = t[int(np.ceil(lag)):]
        if frame is not None:
            idx = idx[(idx // HOP == frame) | ((idx - lag) // HOP == frame)]
        a = y[idx]
        b = np.interp(idx - lag, t, y)
        a -= a.mean()
        b -= b.mean()
        return (a @ b) / np.sqrt((a @ a) * (b @ b) + 1e-20)

    score = similarity(period)
    if score < .72:
        return False
    # Loud vowels at the edges must not vote away a short consonant inside.
    if any(similarity(period, frame) < .45 for frame in range(len(block))):
        return False
    # Reject a competing octave or third harmonic. A nearby pitch one semitone
    # either side must not fit better than the proposed continuation.
    semitone = 2 ** (1 / 12)
    return (score > max(similarity(period / 2), similarity(period / 3)) + .12
            and score > max(similarity(period * semitone), similarity(period / semitone)))


def refine(x, f0):
    """Fill only evidence-backed 20–50 ms dropouts. All detected F0s are retained."""
    frames, pitch, levels, reference = _frames(x, f0)
    result = pitch.astype(np.result_type(pitch.dtype, np.float32), copy=True)
    stats = dict(candidates=0, filled_gaps=0, filled_frames=0)
    edges = np.flatnonzero(np.diff(np.pad(pitch == 0, 1)))
    for begin, end in edges.reshape(-1, 2):
        n = int(end - begin)
        if not 2 <= n <= 5 or begin < 3 or end + 3 > len(pitch):
            continue
        stats["candidates"] += 1
        left, right = pitch[begin-3:begin], pitch[end:end+3]
        sides = np.concatenate((left, right))
        if (sides.min() < 80 or sides.max() > 1050
                or sides.max() / sides.min() > 2 ** (1 / 12)):
            continue
        flank = max(np.median(levels[begin-3:begin]), np.median(levels[end:end+3]))
        if levels[begin:end].min() < max(.035 * reference, .22 * flank):
            continue
        lo, hi = float(left[-1]), float(right[0])
        if not _periodic(frames[begin:end], np.sqrt(lo * hi)):
            continue
        result[begin:end] = np.geomspace(lo, hi, n + 2)[1:-1]
        stats["filled_gaps"] += 1
        stats["filled_frames"] += n
    return result, stats


def protect(x, f0):
    """Multiplier for the retrieved-minus-source feature delta, one per F0 frame."""
    frames, pitch, levels, reference = _frames(x, f0)
    voiced = pitch > 0
    active = np.clip((levels / reference - .01) / .04, 0, 1)
    # Normalized derivative power highlights sibilants. Avoid treating bright,
    # narrow-band harmonics as noise by discounting the strongest nine bins
    # (roughly three Hann-windowed partials).
    rough = np.mean(np.diff(frames, axis=1) ** 2, axis=1) / (levels**2 + 1e-12)
    hiss = np.clip((rough - .45) / 1.05, 0, 1)
    ids = np.flatnonzero((hiss > 0) & (active > 0))
    for start in range(0, len(ids), 2048):
        idx = ids[start:start+2048]
        energy = np.abs(np.fft.rfft(frames[idx] * np.hanning(HOP), axis=1)) ** 2
        tonal = np.partition(energy, -9, axis=1)[:, -9:].sum(axis=1)
        diffuse = 1 - tonal / (energy.sum(axis=1) + 1e-12)
        hiss[idx] *= np.clip((diffuse - .1) / .35, 0, 1)

    transition = np.zeros(len(pitch), dtype=np.float32)
    changed = voiced[1:] != voiced[:-1]
    transition[1:] = changed
    transition[:-1] = np.maximum(transition[:-1], changed)
    # The base retriever already scales unvoiced frames to 28% of the rate.
    # Apply only a modest further reduction on these frames, including breaths.
    reduction = np.where(voiced, np.maximum(.22 * transition, .36 * hiss),
                         np.maximum(.14 * transition, .07 + .13 * hiss))
    smooth = np.convolve(np.pad(reduction, 1, mode="edge"), [.2, .6, .2], mode="valid")
    return (1 - active * np.where(voiced, smooth, np.minimum(smooth, .20))).astype(np.float32)
