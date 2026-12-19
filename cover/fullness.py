"""Opt-in controls on top of the continuous-pitch / voiced RVC checkpoint.

The source branch only changes the NSF excitation. The independent dynamics
branch works on the dry voice before any light compression or room processing.
"""
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, percentile_filter
import torch
from torch import nn
from torch.nn import functional as F

from . import audio, voice
from .source_split import SplitSource

PROFILE = Path(__file__).with_name("body_profile.json")
HOP = audio.SR // 100
PERIODIC, NOISE = .55, .35
MAX_BOOST = 5.


class VowelGate(nn.Module):
    """Soft periodic/noise balance on stable voiced runs, 10 ms per frame."""
    def forward(self, f0):
        hz = f0.float()
        voiced = (hz >= 70) & (hz <= 1050)
        # Leave both sides of a boundary unchanged. Interpolation into an
        # unvoiced sample must not change the consonant/noise excitation.
        v = voiced.float()[:, None, :]
        interior = F.avg_pool1d(v, 3, 1, 1)[:, 0] == 1
        support = F.avg_pool1d(v, 13, 1, 6)[:, 0]
        pitch = 12*torch.log2(hz.clamp_min(1.)/330.)
        change = torch.diff(pitch, dim=1, prepend=pitch[:, :1]).abs()
        stability = 1./(1.+(change/1.35).square())
        # Back off in high register; protect transitions and short attacks.
        register = 1. - .40*((pitch-5)/9).clamp(0.,1.)
        g = support.square()*stability*register*interior
        return torch.stack((1.+PERIODIC*g, 1.-NOISE*g), dim=-1)


@contextmanager
def fuller_source(net):
    if getattr(net,"conditioning",None) != "pitch":
        raise ValueError("声源控制需要连续音高与清浊模型")
    original = net.dec.m_source
    if isinstance(original, SplitSource):
        raise ValueError("禁止叠加其他声源分支")
    split = SplitSource(original)
    split.gate = VowelGate()
    net.dec.m_source = split.eval()
    try:
        yield
    finally:
        net.dec.m_source = original


def convert_source(x, pitch, cuts, plan, device, rate, n, update, *, loaded, feature_cache=None):
    plan["source_control"] = dict(periodic_max=1+PERIODIC, noise_min=1-NOISE, window_ms=130)
    with fuller_source(loaded[1]):
        return voice.convert(x, pitch, cuts, plan, device, rate, n, update,
                             loaded=loaded, feature_cache=feature_cache)


def level_curve(dry, f0, shift, profile):
    """Return bounded dB corrections at 10 ms centers; no boost in silence."""
    frames = np.pad(dry, (0, -len(dry)%HOP)).reshape(-1,HOP)
    if f0.ndim == 1 and len(frames)>1 and len(dry)%(2*HOP)==1 and len(f0)==len(frames)-1:
        f0 = np.pad(f0,(0,1))
    if f0.ndim != 1 or len(f0) not in (len(frames), len(frames)+1):
        raise ValueError("力度音高轨未对齐")
    f0 = f0[:len(frames)]
    power = np.mean(frames**2, axis=-1)
    roughness = np.mean(np.diff(frames,axis=1)**2,axis=1)/(power+1e-12)
    voiced = (f0>=70) & (f0<=1050) & (roughness < .4)
    if voiced.sum() < 20:
        return np.zeros(len(frames),dtype="f")
    smooth = gaussian_filter1d(power,3.)
    anchor = np.percentile(smooth[voiced],90)
    active = voiced & (power > max(1e-9,anchor*.005))
    if active.sum() < 20:
        return np.zeros(len(frames),dtype="f")
    # The training profile is relative to each sung clip's 90th percentile.
    # Follow the *phrase* level, not the source singer's individual dips.
    local = percentile_filter(np.where(active,smooth,0.),percentile=90,size=251)
    ref = gaussian_filter1d(np.clip(local,anchor*.18,anchor*3.),18.)
    db = 10*np.log10((smooth+1e-12)/(ref+1e-12))
    hz = f0 * 2.**(shift/12.)
    bins = profile["bins"]
    target = np.interp(np.log2(np.maximum(hz,1.)),np.log2([v["hz"] for v in bins]),
                       [v["median_db"] for v in bins])
    distance = distance_transform_edt(np.pad(active,1))[1:-1]
    strength = np.sin(np.clip((distance-1)/4,0.,1.)*np.pi/2)**2
    # Only correct deficits. Keep weak endings and breaths from swelling.
    correction = np.clip(.72*(target-db),0.,MAX_BOOST)
    protection = np.clip((db+24.)/10.,0.,1.)
    return (gaussian_filter1d(correction,2.)*strength*protection).astype("f")


def reshape_dynamics(dry, f0, plan):
    dry = np.asarray(dry,dtype="f")
    f0 = np.asarray(f0,dtype="f")
    if dry.ndim != 1 or not dry.size or not np.isfinite(dry).all() or not np.isfinite(f0).all():
        raise ValueError("无效的干声或音高轨")
    profile = json.loads(PROFILE.read_text("utf8"))
    if profile["version"]!=1 or profile["clips"]!=163:
        raise ValueError("需要小灯 163 段力度统计")
    db = level_curve(dry, f0, plan["voice_semitones"], profile)
    out = dry.copy()
    # Avoid allocating a full-song float64 time grid.
    grid = np.arange(len(db))+.5
    factor = np.power(10., db/20.)
    for start in range(0,len(out),audio.SR*10):
        piece = out[start:start+audio.SR*10]
        piece *= np.interp(np.arange(start,start+len(piece))/HOP, grid, factor).astype("f")
    # Retain overall vocal loudness relative to the band when used in production.
    level = audio.loudness(dry) if len(dry) >= int(.4*audio.SR) else -np.inf
    delta = level-audio.loudness(out) if np.isfinite(level) else 0.
    out *= np.float32(audio.gain(delta))
    plan["vowel_dynamics"] = dict(clips=profile["clips"], corpus=profile["corpus_sha256"],
                                  boost_max_db=float(db.max()), level_trim_db=float(delta),
                                  above_1db_s=int((db>1.).sum())/100)
    return out
