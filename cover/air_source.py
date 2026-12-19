"""Voiced excitation with a separate filtered aspiration source for RVC v2 40k."""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from . import harmonic as h, silk


def _white_like(x):
    """Derive a private stream per call, without advancing the next RVC draw."""
    # The underlying NSF oscillator has just advanced the appropriate generator.
    # Using its whole state distinguishes successive segments under one song seed.
    state = torch.cuda.get_rng_state(x.device) if x.is_cuda else torch.get_rng_state()
    key = hashlib.blake2b(state.numpy().tobytes(), digest_size=8, person=b"rvc-air-40k")
    rng = torch.Generator(device=x.device).manual_seed(int.from_bytes(key.digest(), "little"))
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=rng)


class AirSource(nn.Module):
    """Add breath inside voiced frames, keeping D's realization for consonants."""

    def __init__(self):
        super().__init__()
        # A broad passband keeps aspiration away from H1 and the top octave.
        # Learn half of a symmetric FIR and the two source gains independently.
        t = torch.arange(-20, 21, dtype=torch.float32)
        window = torch.hann_window(len(t), periodic=False)

        def lowpass(cutoff):
            normalized = 2 * cutoff / 40000
            kernel = normalized * torch.sinc(normalized * t) * window
            return kernel / kernel.sum()

        self.register_buffer("prior", lowpass(6500) - lowpass(1300), persistent=False)
        self.register_buffer("window", window, persistent=False)
        self.taps = nn.Parameter(torch.zeros(21))
        self.gains = nn.Parameter(torch.zeros(2))

    def _filtered(self, reference):
        half = self.taps.tanh()
        delta = torch.cat((half[1:].flip(0), half))
        kernel = self.prior + .025 * delta * self.window
        # Reject DC and normalize white-noise power independently of spectral shape.
        kernel = kernel - kernel.sum() * self.window / self.window.sum()
        kernel = F.normalize(kernel, dim=0)
        return F.conv1d(_white_like(reference), kernel[None, None], padding=len(kernel)//2)

    def forward(self, src, hz, weights, state, *, strength=1.0):
        """state[B,3,T] contains voicing probability, pitched breath and effort."""
        if (hz.ndim != 2 or hz.size(1) == 0 or weights.shape != (len(hz), 9, hz.size(1))
                or state.shape != (len(hz), 3, hz.size(1)) or not 0 <= strength <= 1):
            raise ValueError("声源需要同帧的音高、九路谐波控制、三路发声状态和 0 到 1 的强度")
        if strength == 0:
            return silk.excitation(src, hz, weights)

        # D's H1, H2–H8 and background noise remain phase- and seed-aligned.
        mixed, uv, noise = src.l_sin_gen(hz, h.HOP)
        mixed, noise = mixed.transpose(1, 2), noise.transpose(1, 2)
        w = h.up(weights)
        extra = (h.oscillators(hz) * w[:, 1:8]).sum(1, keepdim=True)
        periodic = mixed - noise
        original = mixed + .55*w[:, :1]*periodic + .4*w[:, 8:]*noise + .028*extra

        voiced, breath, effort = state.clamp(0, 1).split(1, dim=1)
        low = ((400 - hz[:, None]) / 200).clamp(0, 1)
        # Firm lower notes get a small coherent boost. Breath is driven only by
        # the voiced breath estimate and relaxes the periodic source slightly.
        tone = (.025 + .04*low) * effort * (1 - breath) - .07*breath
        air = .07 * src.sine_amp * breath * (1 - .35*effort)
        env = torch.cat((tone, air), 1) * voiced * (hz[:, None] > 0)
        env = F.avg_pool1d(env, 3, 1, 1, count_include_pad=False)
        env = env * (1 + .5*self.gains.tanh())[None, :, None]
        tone, air = h.up(env).split(1, dim=1)
        change = tone * periodic + air * self._filtered(noise)
        # Pooling and interpolation can cross a boundary. Mask after both, then
        # use the same voiced-side half-cosine fade as the joint decoder.
        original = original + strength * uv.transpose(1, 2) * change
        ratio = src.sine_amp / (3*src.noise_std)
        total = torch.lerp(original, noise*ratio, 1-silk.fades(hz))
        return src.l_tanh(src.l_linear(total.transpose(1, 2))).transpose(1, 2)
