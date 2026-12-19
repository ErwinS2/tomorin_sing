"""Offline first-stage peak compressor before the existing K vocal leveller.

Its detector requires both a loud absolute peak relative to the song and
excess crest relative to the local vowel. It neither gates on F0 nor removes
high frequencies. The gain is shared across all samples in the voice path
before that voice feeds DS, Pro-C 2 and both ambience returns. No band sum
or previously mixed output is ever sent through the peak compressor.
"""
from dataclasses import asdict, dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from cover import audio

SR = audio.SR
HOP = round(SR / 1000)
MS = 1000 * HOP / SR


@dataclass(frozen=True)
class Profile:
    above_top_db: float = 6.0
    crest_db: float = 8.8
    ratio: float = 3.0
    knee_db: float = 1.5
    cap_db: float = 2.0
    lookahead_ms: float = 2.0
    release_ms: float = 13.0


PROFILE = Profile()


def _levels(x):
    z = np.pad(x, (0, -len(x) % HOP)).reshape(-1, HOP)
    power = np.mean(z*z, axis=1)
    peak_db = 20*np.log10(np.maximum(abs(z).max(axis=1), 1.e-10))
    def rms_db(sigma_ms):
        return 10*np.log10(gaussian_filter1d(power, sigma_ms/MS, mode="nearest").clip(1.e-20))
    # A sparse recording should not let the silence percentile set the threshold.
    short = rms_db(4.)
    top = max(float(np.percentile(short, 97.)), float(peak_db.max())-21., -110.)
    return peak_db, rms_db(28.), top


def _control(peak, local, top, cfg):
    if not (cfg.ratio >= 1. and 0 < cfg.knee_db <= 5. and 0 < cfg.cap_db <= 3.
            and 1. <= cfg.lookahead_ms <= 6. and 5. <= cfg.release_ms <= 40.):
        raise ValueError("快速压缩参数超出范围")
    excess = np.minimum(peak-top-cfg.above_top_db, peak-local-cfg.crest_db)
    knee = cfg.knee_db
    soft = np.where(excess > knee/2, excess, (excess+knee/2).clip(min=0.)**2 / (2*knee))
    request = np.minimum(soft*(1-1/cfg.ratio), cfg.cap_db)
    # The absolute peak detector has no algorithmic delay. An offline envelope
    # starts to close before a spike and then releases with exponential memory.
    lead = round(cfg.lookahead_ms/MS)
    hold = maximum_filter1d(request, size=2*lead+1, mode="nearest")
    decay = np.exp(-MS/cfg.release_ms)
    reduction = np.empty_like(hold)
    value = 0.
    for i, v in enumerate(hold):
        value = max(float(v), value*decay)
        reduction[i] = value
    # Let go faster at a drop to weak or silent material; no long gain tail
    # triggered by a loud preceding syllable. Smooth the controls, not the PCM.
    guard = np.clip((maximum_filter1d(peak, 5)-top+17.)/10., 0., 1.)
    reduction = gaussian_filter1d(reduction*guard, .65*lead, mode="nearest")
    reduction[reduction < .005] = 0.
    return reduction, request


def fast(dry, cfg=PROFILE):
    """Return a fresh mono float32 signal, plus auditable gain statistics."""
    if (dry.ndim != 1 or dry.dtype != np.float32 or len(dry) < SR//2
            or not np.isfinite(dry).all() or not np.any(dry)):
        raise ValueError("输入应为有效的 44.1 kHz 单声道浮点干声")
    peak, local, top = _levels(dry)
    reduction, request = _control(peak, local, top, cfg)
    grid = np.arange(len(reduction))*HOP+(HOP-1)/2
    grid_gain = np.power(10., -.05*reduction)
    y = np.empty_like(dry)
    for a in range(0, len(dry), 10*SR):
        b = min(a+10*SR, len(dry))
        y[a:b] = dry[a:b] * np.interp(np.arange(a, b), grid, grid_gain).astype("f")
    active = local > top-26
    triggered = request >= .05
    stats = dict(profile=asdict(cfg), hop_samples=HOP, level_dbfs=top, grid_frames=len(request),
                 triggered_frames=int(triggered.sum()),
                 triggered_events=int(np.count_nonzero(triggered & ~np.r_[False, triggered[:-1]])),
                 reduction_max_db=float(reduction.max()),
                 reduction_p99_db=float(np.percentile(reduction[active],99)) if active.any() else 0.,
                 above_01_s=float((reduction > .1).sum()*HOP/SR))
    return y, stats


def render(song, band, dry, guide, hz, steps, vocal_db, room, *, compress=True, mode="whole",
           original_lead=None):
    """K with a selective first compressor on the vocal. Original K untouched."""
    from cover import whole
    if not compress:
        raise ValueError("双级压缩要求开启 K 主唱压缩")
    first, detail = fast(dry)
    out = whole.render(song, band, first, guide, hz, steps, vocal_db, room, compress=True,
                       mode=mode, original_lead=original_lead)
    out[-1]["production"]["peak_compressor"] = detail
    return out
