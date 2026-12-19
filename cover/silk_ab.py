"""Optional, training-free controls for the audited D model. Do not mutate its state."""
import math

import torch
from torch.nn import functional as F

from cover import harmonic as h, silk

MODES = dict(A="original", B="latent", C="gaps", D="both")
RANDOM_REDUCTION = .57
GAP_DB = 6.


def confidence(f0, acoustic):
    """Focus on stable sustained voicing and protect transitions and quiet tails."""
    motion, _ = silk.context(f0)
    level = acoustic[:, None, :, 2]
    energy = ((level + .78)/.56).clamp(0., 1.)
    stable = motion * energy
    # Smooth the control, then confine it to the voiced interior.
    return h.stable(f0) * F.avg_pool1d(stable, 5, 1, 2)


def soften_gaps(wave, f0, gate):
    """Reduce only upper inter-partial energy in a centered, phase-preserving STFT.

    Preserve more bandwidth for partials during bent notes. A second protection
    mask releases the filter on bright unpitched consonants and breath.
    """
    size, hop = h.FFT, h.HOP
    n = wave.shape[-1]
    if n != f0.size(1)*hop or wave.shape != (len(f0),1,n):
        raise ValueError("需要 40 kHz 单声道输出和逐帧音高")
    pad = (size-hop)//2
    window = torch.hann_window(size, device=wave.device)
    x = F.pad(wave[:,0].float(),(pad,pad)).unfold(1,size,hop)
    spec = torch.fft.rfft(x*window)
    bins = torch.arange(size//2+1,device=wave.device)*25.
    pitch = f0.unsqueeze(-1).clamp_min(70.)
    harmonic = (bins/pitch).round()
    distance = (bins-harmonic*pitch).abs()
    nearby = F.avg_pool1d(f0[:,None],3,1,1).transpose(1,2)
    # Leave at least 40 Hz either side of each peak, widening with pitch error.
    keep = (.125*pitch).clamp_min(40.) + harmonic*(pitch-nearby).abs().clamp_max(8.)
    edge = ((distance-keep)/(.21*pitch).clamp_min(30.)).clamp(0.,1.)
    gap = edge.square()*(3-2*edge)
    band = ((bins-2600)/1200).clamp(0.,1.)*((13500-bins)/2500).clamp(0.,1.)
    power = spec.abs().square()
    share = (power*band).sum(-1)/(power.sum(-1)+1e-8)
    vowel = ((.28-share)/.21).clamp(0.,1.)
    strength = gate.transpose(1,2)*vowel.unsqueeze(-1)
    delta = torch.expm1(-(GAP_DB*math.log(10)/20)*strength*gap*band)
    diff = torch.fft.irfft(spec*delta,n=size)*window
    residual = F.fold(diff.transpose(1,2),(1,n+2*pad),(1,size),stride=(1,hop))
    # 75% overlap gives a constant 1.5 sum of squared Hann windows.
    # Constrain the residual again in sample time to avoid leakage into silence.
    mask = h.up(h.stable(f0))
    return wave+residual[:,0,:,pad:pad+n]*mask/1.5


class Variant:
    """The same speaker network, phone features and random draws for all four arms."""
    def __init__(self, net, mode):
        if mode not in MODES.values() or net.dec.mode!="joint" or net.conditioning!="pitch":
            raise ValueError("仅支持 D 版和指定对照条件")
        self.net, self.mode, self.conditioning = net, mode, net.conditioning

    @torch.inference_mode()
    def infer(self, phone, lengths, pitch, f0, sid, *, acoustic, noise_scale=.66666):
        scale = noise_scale
        if self.mode != "original":
            gate = confidence(f0,acoustic)
            if self.mode in ("latent","both"):
                scale = noise_scale*(1.-RANDOM_REDUCTION*gate)
        result = self.net.infer(phone,lengths,pitch,f0,sid,acoustic=acoustic,noise_scale=scale)
        if self.mode in ("gaps","both"):
            return (soften_gaps(result[0],f0,gate),*result[1:])
        return result
