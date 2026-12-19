"""Opt-in control of the periodic and noise components of RVC's NSF source."""
import torch
from torch import nn
from torch.nn import functional as F


class SourceGate(nn.Module):
    """Two frame gains in [0.5, 1.5]. Construction consumes no random draws."""

    def __init__(self, voiced_threshold=0.):
        super().__init__()
        self.threshold = voiced_threshold
        self.weight = nn.Parameter(torch.zeros(2, 5))
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, f0):
        # f0 is [batch, frames], in Hz after transposition. A voicing edge is
        # a separate feature, never a giant slide from 0 Hz to the next note.
        hz = f0.detach().float()
        voiced = (hz > self.threshold).float()
        pitch = torch.log2(hz.clamp_min(1.) / 220.).clamp(-2., 2.) * voiced
        prior = torch.cat((pitch[:, :1], pitch[:, :-1]), dim=1)
        prev_v = torch.cat((voiced[:, :1], voiced[:, :-1]), dim=1)
        slide = (6. * (pitch - prior)).clamp(-1., 1.) * voiced * prev_v
        features = torch.stack((voiced, pitch, slide, slide.abs(), voiced - prev_v), dim=-1)
        raw = F.linear(features.to(self.weight), self.weight, self.bias)
        return 1. + .5 * torch.tanh(raw)


class SplitSource(nn.Module):
    """Install after loading the old checkpoint via net.dec.m_source = SplitSource(...).

    Existing state keys and modules are reused. Only gate.weight and gate.bias
    are new. Set enabled=False for a paired control without removing the gate.
    """

    def __init__(self, original_source, enabled=True):
        super().__init__()
        self.l_sin_gen = original_source.l_sin_gen
        self.l_linear = original_source.l_linear
        self.l_tanh = original_source.l_tanh
        self.gate = SourceGate(self.l_sin_gen.voiced_threshold).to(self.l_linear.weight)
        self.enabled = enabled
        self.train(original_source.training)

    def forward(self, x, upp=1):
        mixed, _, noise = self.l_sin_gen(x, upp)
        if self.enabled:
            # One realization of both components. Add only the gain residuals
            # so the all-zero initialization never rounds a recombined source.
            delta = self.gate(x) - 1.
            delta = F.interpolate(delta.transpose(1, 2), size=mixed.shape[1],
                                  mode="linear", align_corners=False).transpose(1, 2)
            periodic_gain, noise_gain = delta.to(mixed).split(1, dim=-1)
            mixed = mixed + (mixed - noise) * periodic_gain + noise * noise_gain
        merged = self.l_tanh(self.l_linear(mixed.to(dtype=self.l_linear.weight.dtype)))
        return merged, None, None
