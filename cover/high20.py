"""Pitch-synchronous residuals for the first two 40 kHz NSF injection banks.

Call attach(voice) after building a fresh Voice11, before building the optimizer
or loading the high-register state dict. The original weights are untouched.
"""
from contextvars import ContextVar
from functools import partial
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from cover.performance import SEGMENT, gather
from cover.stage11 import Voice11

VERSION = 1
FACTORS = ("phase_matched_fundamental", "high_excitation_bank_1", "high_excitation_bank_2")
_current = ContextVar("high20_injection", default=None)


def _smooth(x):
    a = x.clamp(0., 1.)
    return a.square() * (3. - 2. * a)


@torch.no_grad()
def _fundamental(osc, hz, phase):
    """Project onto the voiced carrier already present, excluding broadband air.

    Use the synthesis phase, including the phase at the left edge of a training
    crop. No new oscillator seed, time resampling or F0 modification is used.
    """
    hz = hz.float()
    t = torch.arange(1, 401, device=hz.device) / 40000.
    sine = torch.sin((2*math.pi) * (phase.float()[:, :, None] + hz[:, :, None]*t))
    s = sine - sine.mean(-1, keepdim=True)
    samples = osc.detach().float().reshape(*hz.shape, 400)
    ac = samples - samples.mean(-1, keepdim=True)
    energy = s.square().mean(-1)
    amplitude = (ac*s).mean(-1)/energy.clamp_min(.10)
    purity = amplitude.square()*energy/ac.square().mean(-1).clamp_min(1.e-6)
    # Reject diffuse frames and implausible octave errors. Keep a little
    # headroom at very high frequencies where the projection is less reliable.
    amount = _smooth((hz-700.)/290.) * _smooth((1550.-hz)/245.)
    amount = amount * _smooth((purity-.24)/.52)
    # Smooth the coefficient, not the phase. Silence remains exactly zero.
    gains = (amount * amplitude.clamp(-.13, .13))[:, None]
    smooth = F.interpolate(gains, scale_factor=400, mode="linear", align_corners=False)
    return smooth * sine.reshape(len(hz), 1, -1)


class _Correction(nn.Module):
    def __init__(self, conv, first):
        super().__init__()
        self.first = first
        w = conv.weight
        self.gain = nn.Parameter(w.new_zeros(w.shape[0],1,1))
        self.shape = nn.Parameter(torch.zeros_like(w))
        # Contract the *impulse response* about its centre, preserving the
        # spatial alignment and tap sum. This widens the first bank's passband
        # for the projected tone without boosting the stochastic source.
        n = w.size(-1)
        x = torch.arange(n,device=w.device,dtype=torch.float32)
        pos = (x-(n-1)/2.)*.68 + (n-1)/2.
        warp = (1.-(pos[:,None]-x[None,:]).abs()).clamp_min(0.)
        self.register_buffer("warp",warp,persistent=False)

    def forward(self, base, carrier, hz):
        # The base convolution still receives its ordinary training gradient.
        # Stop gradients through the reference kernel and carrier so this
        # branch cannot inflate the air channel to solve a high-note loss.
        with torch.autocast(device_type=hz.device.type, enabled=False):
            w = base.weight.detach().float()
            if self.first:
                wide = w @ self.warp.float()
                # Give the projected fundamental some headroom to counter the
                # measured passband roll-off. No gain is applied to noise.
                delta = .81*(wide-w) + (.34+.46*torch.tanh(5*self.gain.float()))*wide
            else:
                delta = (.22+.24*torch.tanh(5*self.gain.float()))*w
            scale = w.square().mean(-1,keepdim=True).clamp_min(1.e-12).sqrt()
            correction = .20*scale*torch.tanh(5*self.shape.float())
            kernel = delta + correction
        extra = F.conv1d(carrier,kernel,stride=base.stride,padding=base.padding)
        # Only write to high voiced frames, including at the ends of crops.
        gate = _smooth((hz.float()-700.)/65.) * _smooth((1550.-hz.float())/100.)
        b,c,_ = extra.shape
        return (extra.reshape(b,c,hz.size(1),-1)*gate[:,None,:,None].to(extra)).flatten(2)


def _inject(index, layer, inputs, result):
    scope = _current.get()
    if scope is None or scope[0].trunk.dec.base.noise_convs[index] is not layer:
        return result
    model, hz, phase, carrier = scope
    if carrier is None:
        carrier = _fundamental(inputs[0], hz, phase)
        scope[3] = carrier
    return result + model.high20[index](layer, carrier, hz).to(result)


def _decode(self, z, hz, phone, lengths, speaker, acoustic, cues, controls, detail,
            initial, switch, starts=None):
    valid = torch.arange(hz.size(1),device=hz.device)[None] < lengths[:,None]
    pair = gather(torch.stack((hz*valid,initial),dim=1),starts,SEGMENT)
    # A per-call scope keeps the sealed decoder unchanged, including its
    # alternate training pass, and cannot leak a previous clip's controls.
    token = _current.set([self,pair[:,0],pair[:,1],None])
    try:
        return Voice11.decode_detail(self,z,hz,phone,lengths,speaker,acoustic,cues,
                                     controls,detail,initial,switch,starts)
    finally:
        _current.reset(token)


def attach(model):
    """Extend a Voice11 in place. New parameters are all under high20.*."""
    if not isinstance(model,Voice11):
        raise TypeError("需要 40 kHz Voice11 歌声生成器")
    if hasattr(model,"high20"):
        return model
    layers = model.trunk.dec.base.noise_convs
    if len(layers)!=4 or any(layers[i].weight.shape!=(c,1,2*s) or
                             layers[i].stride!=(s,) or layers[i].padding!=(s//2,)
                             for i,(c,s) in enumerate(((256,40),(128,4)))):
        raise ValueError("声码器的激励注入层与 40 kHz 底模不一致")
    model.high20 = nn.ModuleList([_Correction(layers[i],i==0) for i in range(2)])
    model.high20.train(model.training)
    for i in range(2):
        layers[i].register_forward_hook(partial(_inject,i))
    model.decode_detail = MethodType(_decode,model)
    return model
