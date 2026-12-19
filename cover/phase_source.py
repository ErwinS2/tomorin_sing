"""Phase-aligned 40 kHz NSF excitation and an oversampled output nonlinearity."""
import math

import torch
from torch.nn import functional as F

from . import harmonic as h, silk


def frame_phase(hz):
    """Cycles at the left edge of each 10 ms frame. Compute before taking cuts."""
    if hz.ndim != 2 or hz.size(1) == 0:
        raise ValueError("需要非空的批量基频轨迹")
    # Wrap in double precision before converting to the synthesis dtype. A
    # float32 running total loses sample accuracy over a multi-minute song.
    turns = hz[:, :-1].to(torch.float64).cumsum(dim=1) / 100
    return F.pad(turns.remainder(1.), (1, 0)).to(hz)


def _partials(hz, phase):
    # RVC advances one sample before emitting the first sine value.
    within = hz[:, :, None] / 40000 * torch.arange(1, h.HOP + 1, device=hz.device)
    start = frame_phase(hz) if phase is None else phase.remainder(1.).to(hz)
    # The original H2–8 path can technically see interpolated weights in an
    # unvoiced frame. Keep even that legacy corner case sample-identical.
    turns = torch.fmod(within[:, :, -1:] + .5, 1.) - .5
    legacy = F.pad(turns.cumsum(1).fmod(1.), (0, 0, 1, -1))
    offset = torch.where(hz[:, :, None] > 0, start[:, :, None], legacy)
    cycles = (within + offset).reshape(len(hz), 1, -1)
    order = torch.arange(1, 9, device=hz.device)[None, :, None]
    return torch.sin(2*math.pi*(cycles*order))


def _attack(onset):
    # Only damp a rising edge. Even a held detector output recovers in 20 ms.
    prior = F.avg_pool1d(F.pad(onset, (4, 0)), 4, 1)[..., :-1]
    edge = F.relu(onset - prior)
    smooth = F.avg_pool1d(edge, 3, 1, 1, count_include_pad=False)
    return F.interpolate(smooth, scale_factor=h.HOP//2, mode="linear", align_corners=False)


def excite(air, src, hz, weights, state, onset, phase, *, strength=1.0):
    """Apply the trained AirSource parameters on a shared H1–H8 phase grid.

    onset is [B,1,2*T] on a 5 ms grid. phase is [B,T] in cycles at the
    start of each frame, or None for an independent contiguous excerpt.
    """
    if (hz.ndim != 2 or hz.size(1) == 0 or weights.shape != (len(hz), 9, hz.size(1))
            or state.shape != (len(hz), 3, hz.size(1)) or onset.shape != (len(hz), 1, 2*hz.size(1))
            or (phase is not None and phase.shape != hz.shape) or not 0 <= strength <= 1):
        raise ValueError("声源、起音和相位未对齐或控制强度超出范围")
    if strength == 0:
        return silk.excitation(src, hz, weights)

    # Draw from the original source exactly once. Discard only its local sine.
    _, uv, noise = src.l_sin_gen(hz, h.HOP)
    uv, noise = uv.transpose(1, 2), noise.transpose(1, 2)
    waves = _partials(hz, phase)
    w = h.up(weights)
    ramp = 1 - .06*strength*uv*_attack(onset.clamp(0, 1))
    periodic = src.sine_amp * waves[:, :1] * uv * ramp
    extra = (waves[:, 1:] * w[:, 1:8]).sum(1, keepdim=True) * ramp
    original = noise + periodic + .55*w[:, :1]*periodic + .4*w[:, 8:]*noise + .028*extra

    voiced, breath, effort = state.clamp(0, 1).split(1, dim=1)
    low = ((400 - hz[:, None]) / 200).clamp(0, 1)
    tone = (.025 + .04*low) * effort * (1 - breath) - .07*breath
    aspiration = .07 * src.sine_amp * breath * (1 - .35*effort)
    env = torch.cat((tone, aspiration), 1) * voiced * (hz[:, None] > 0)
    env = F.avg_pool1d(env, 3, 1, 1, count_include_pad=False)
    env = env * (1 + .5*air.gains.tanh())[None, :, None]
    tone, aspiration = h.up(env).split(1, dim=1)
    change = tone * periodic + aspiration * air._filtered(noise)
    original = original + strength * uv * change
    ratio = src.sine_amp / (3*src.noise_std)
    total = torch.lerp(original, noise*ratio, 1-silk.fades(hz))
    return src.l_tanh(src.l_linear(total.transpose(1, 2))).transpose(1, 2)


def antialias_tanh(x):
    """2× half-band interpolation, tanh and centered low-pass decimation.

    The even branch of a half-band sinc is a unit impulse. Only synthesize
    odd samples, including the halo needed by the return filter. The two
    symmetric half-sample shifts cancel without trimming any output samples.
    """
    if x.ndim != 3 or x.size(1) != 1 or not x.size(2):
        raise ValueError("需要 [B,1,N] 非空单声道解码信号")
    t = torch.arange(32, dtype=x.dtype, device=x.device) - 15.5
    kernel = torch.sinc(t) * torch.blackman_window(32, periodic=False, dtype=x.dtype, device=x.device)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    odd = F.conv1d(F.pad(x, (31, 31), mode="replicate"), kernel)
    return .5 * (x.tanh() + F.conv1d(odd.tanh(), kernel))
