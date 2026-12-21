"""DDSP-SVC 6.3 student for one voice.

The subtractive source, unit stack and RF path are derived from DDSP-SVC 6.3
(Copyright 2023 yxlllc, MIT, see vendor/ddsp_svc/LICENSE). The waveform generator here is
the differentiable auxiliary of the acoustic model. Final audio uses the local
pitch-conditioned NSF vocoder. This module does not load any audio or speaker.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from vendor.ddsp_svc.unit2control import Unit2Control
from vendor.ddsp_svc.lynxnet2 import LYNXNet2
from vendor.ddsp_svc.reflow import RectifiedFlow

SR = 44100
HOP = 512
N = 2048
DIM = 128
SCHEMA = 45


def smooth(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def average(x, k):
    return F.avg_pool1d(F.pad(x.transpose(1, 2), (k // 2, k // 2), mode="replicate"), k, 1).transpose(
        1, 2
    )


def register(target, depth=2.0):
    """B,T,1. At a steady 1100 Hz, depth 2 gives 979.99 Hz. Monotone for depths up to 2.5."""
    zone = smooth((target - 850.0) / 250.0)
    # Do not let transitions change a neighbouring clear middle-register note.
    semis = depth * (0.68 * zone + 0.32 * average(zone, 5)) * smooth((target - 800.0) / 50.0)
    return target * torch.exp2(-semis / 12.0)


def zeros(module):
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


def spec(x, window):
    y = F.pad(x, (768, 768), mode="reflect")
    return torch.stft(y, N, HOP, N, window, center=False, return_complex=True).abs().transpose(1, 2)


def overlap_add(z, window):
    # Inverse of a centred, 75%-overlapped Hann STFT. The interior weight is 1.5.
    # Make the exact edge compensation explicit to avoid a CUDA NOLA sync per step.
    n = (z.shape[-1] - 1) * HOP
    frames = torch.fft.irfft(z.transpose(1, 2), n=N) * window
    out = F.fold(frames.transpose(1, 2), (1, n + N), (1, N), stride=(1, HOP)).flatten(1)[
        :, N // 2 : -N // 2
    ]
    weight = F.fold(
        window.square()[None, :, None].expand(1, N, z.size(-1)), (1, n + N), (1, N), stride=(1, HOP)
    )
    return out / weight.flatten(1)[:, N // 2 : -N // 2]


def articulation(c):
    """Soft consonant-vowel transition evidence on the inference grid.
    A strong breath alone must not open the detail branch.
    """
    uv, cert, active, bright, rel, flux, corr, fric, inhale = c[:, :, 2:11].split(1, dim=-1)
    voiced = uv * cert * active
    nxt = F.max_pool1d(F.pad(average(voiced, 5).transpose(1, 2), (0, 12)), 13, 1).transpose(1, 2)
    attack = (uv - F.pad(uv[:, :-4], (0, 0, 4, 0))).relu()
    raw = (0.84 * fric + 0.55 * flux.relu() + 0.45 * attack) * active * nxt * (1.0 - 0.65 * inhale)
    return (0.68 * raw + 0.32 * average(raw, 7)).clamp(0.0, 1.0)


def onset_gate(c):
    # Short weak consonants can have low energy, but should precede a voiced sound.
    # A sustained breath alone never opens the new path.
    uv, cert, active, bright, rel, flux, corr, fric, inhale = c[:, :, 2:11].split(1, dim=-1)
    voiced = uv * cert * active
    future = F.max_pool1d(F.pad(average(voiced, 3).transpose(1, 2), (0, 11)), 12, 1).transpose(1, 2)
    back = F.pad(voiced[:, :-5], (0, 0, 5, 0))
    rise = (voiced - back).relu()
    vowel = (0.47 * flux.relu() + 0.60 * rise) * (0.6 + 0.4 * uv)
    edge = (0.86 * fric + vowel) * future * (0.27 + 0.73 * active) * (1.0 - 0.80 * inhale)
    # Extend into the first 35 ms of the vowel, keeping event timing intact.
    return (0.52 * edge + 0.31 * average(edge, 5) + 0.17 * F.pad(edge[:, :-3], (0, 0, 3, 0))).clamp(
        0.0, 1.0
    )


class Pronunciation(nn.Module):
    """Residual RF conditioning from short content changes and voicing cues only."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 96), nn.SiLU())
        self.mix = nn.Sequential(nn.Linear(3 * 96 + 9, 160), nn.SiLU(), zeros(nn.Linear(160, DIM)))

    def forward(self, units, c):
        z = self.embed(units)
        slow = average(z, 9)
        delta = z - F.pad(z[:, :-2], (0, 0, 2, 0), mode="replicate")
        code = torch.cat((z, z - slow, delta, c[:, :, 2:11]), -1)
        return 0.68 * onset_gate(c) * self.mix(code).float().tanh()


class RegisterHead(nn.Module):
    """Envelope at a reference register; normalized spectral filters follow the sung pitch."""

    def __init__(self, width):
        super().__init__()
        self.tone = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 80), nn.SiLU())
        self.shape = nn.Sequential(nn.Linear(80 * 2 + 4, 96), nn.SiLU(), zeros(nn.Linear(96, 5)))

    def forward(self, x, hz, reference, frequency, top, cert):
        z = self.tone(x)
        slope = (hz / average(hz, 7).clamp_min(48.0)).log2().clamp(-0.5, 0.5)
        gap = (hz / reference).log2()
        state = torch.cat((z, average(z, 17), gap * 6.0, slope, (hz / 1000.0).log2(), cert), dim=2)
        curves = self.shape(state).float().tanh() * top * (0.4 + 0.6 * cert)
        # Gather only the nearest harmonic. Below H1/2 or beyond H5, the adapter is silent.
        harmonic = frequency / hz
        closest = harmonic.round()
        distance = (harmonic - closest) * hz
        window = (1.0 - (distance / (55.0 + hz * 0.044)).abs()).clamp(0.0, 1.0)
        dg = torch.gather(curves, 2, closest.long().clamp(1, 5) - 1)
        return dg * window * ((closest >= 1.0) & (closest <= 5.0)).float() * 0.44


def bands_at(err, centres, hz):
    # All target values are recordings, never hardcoded upper-partial amplitudes.
    ratios = hz.new_tensor([0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
    hz = hz * ratios
    with torch.no_grad():
        idx = torch.searchsorted(centres, hz.contiguous()).clamp(1, centres.numel() - 1)
        a, b = centres[idx - 1], centres[idx]
        weight = ((hz - a) / (b - a).clamp_min(1.0)).clamp(0.0, 1.0)
    return torch.lerp(torch.gather(err, 2, idx - 1), torch.gather(err, 2, idx), weight)


class Source(nn.Module):
    def __init__(self, width=512, layers=6):
        super().__init__()
        self.register_buffer("window", torch.hann_window(N))
        self.register_buffer("freq", torch.fft.rfftfreq(N, 1 / SR)[None, None])
        self.register_buffer("t", torch.arange(HOP, dtype=torch.float32))
        splits = {
            k: N // 2 + 1
            for k in ("harmonic_magnitude", "harmonic_phase", "noise_magnitude", "noise_phase")
        }
        self.unit2ctrl = Unit2Control(
            768,
            HOP,
            1,
            splits,
            num_layers=layers,
            dim_model=width,
            use_norm=True,
            use_attention=False,
            use_pitch_aug=True,
        )
        # Replace the original unused scalar inputs by register and source reliability.
        self.state = nn.Sequential(nn.Linear(11, 96), nn.SiLU(), nn.Linear(96, width))
        self.events = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 5))
        self.air = nn.Sequential(nn.Linear(width + 5, 96), nn.SiLU(), zeros(nn.Linear(96, 3)))
        self.fundamental = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), zeros(nn.Linear(64, 1)))
        # Shared control network learns the speaker. A residual adapter carries only
        # the register correction for high notes. It has no access to target features.
        self.upper = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU(), zeros(nn.Linear(128, width))
        )
        # Zero-initialized local detail residual. Receives neither a target mel nor
        # the clean speaker's waveform. Keep direct conditioning active in parallel.
        self.detail_in = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.SiLU())
        self.detail_out = zeros(nn.Linear(192, width))
        self.upper_color = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), zeros(nn.Linear(64, 12)))

        self.register_head = RegisterHead(width)

    def excitation(self, f0, init=None):
        t = self.t
        s = f0 / SR
        diff = F.pad(s[:, 1:] - s[:, :-1], (0, 0, 0, 1))
        r = s * (t + 1.0) + 0.5 * diff * t * (t + 1.0) / HOP
        s = s + diff * t / HOP
        phase = torch.fmod(r[:, :, -1:] + 0.5, 1.0) - 0.5
        r = r + F.pad(phase.cumsum(1).fmod(1.0)[:, :-1], (0, 0, 1, 0))
        if init is not None:
            r = r + init
        return torch.sinc((r - r.round()) / (s + 1.0e-5))

    def forward(self, units, c, acoustic=None, phase=None, excitation_noise=None):
        assert c.size(-1) == 11
        requested = c[:, :, :1].clamp(48.0, 2100.0)
        hz = requested
        # Keep reference conditioning distinct from the physical excitation.
        anchor = register(requested) if acoustic is None else acoustic.clamp(48.0, 2100.0)
        volume = c[:, :, 1:2]
        uv, quality, active, bright, rel, flux, corr, fric, inhale = c[:, :, 2:].split(1, dim=2)
        voiced = average(uv, 3) * 0.44 + uv * 0.56
        top = smooth((requested - 720.0) / 310.0) * voiced
        u = self.unit2ctrl
        tone = self.excitation(hz, phase)
        noise = torch.randn_like(tone) if excitation_noise is None else excitation_noise
        periodic = 0.035 + 0.965 * voiced * (0.76 + 0.24 * quality)
        excitation = torch.cat((tone * periodic, noise), dim=-1)
        x = (u.stack(units.transpose(1, 2)) + u.stack2(excitation.transpose(1, 2))).transpose(1, 2)
        loghz = (anchor / 400.0).log2()
        state = torch.cat((loghz, torch.log1p(volume * 25.0), c[:, :, 2:]), dim=2)
        x = (
            x
            + u.volume_embed(volume)
            + self.state(state)
            + 0.18 * u.f0_embed(loghz)
            + 0.12 * u.phase_embed(quality)
        )
        # The pitch-augmentation channel is reserved for register, not the source singer.
        x = x + u.aug_shift_embed(top)
        x = u.norm(u.decoder(x))
        x = x + 0.33 * top * self.upper(x)
        # 81 ms neighbourhood. Differentiate weak onsets from stable voiced air.
        detail = self.detail_in(x)
        change = detail - average(detail, 7)
        x = x + 0.28 * articulation(c) * self.detail_out(torch.cat((detail, change), -1))
        logits = self.events(x).float()
        event = logits.sigmoid()
        # Predicted pitched air and light head voice are distinct from unvoiced friction.
        mix = torch.cat((x, event), dim=-1)
        low, high, release = self.air(mix).float().tanh().split(1, dim=2)
        root = self.fundamental(x).float().tanh()
        color = self.upper_color(x).float().tanh()
        hm, hp, nm, np_ = u.dense_out(x).float().chunk(4, dim=-1)
        with torch.autocast(device_type=units.device.type, enabled=False):
            slope = smooth((self.freq - 1600.0) / 4400.0)
            air = 0.72 * (low + (high - low) * slope) + 0.28 * release * (
                event[:, :, 2:3] + event[:, :, 3:4]
            )
            # Root-only residual, equivalent to at most 3.9 dB at the top of the range.
            rootband = ((self.freq - hz) / 64.0).square().neg().exp()
            body = root * (0.22 + 0.23 * top) * voiced * rootband
            profile = F.interpolate(color * top, size=N // 2 + 1, mode="linear", align_corners=True)
            partials = self.register_head(x.float(), hz, anchor, self.freq, top, quality)
            a = hm + body + 0.43 * profile + periodic.log() + partials
            b = nm + air - 0.16 * voiced * quality
            amp = torch.cat((a, b), 0).clamp(-12.0, 7.0).exp()
            filt = torch.polar(amp, math.pi * torch.cat((hp, np_), 0))
            filt = torch.cat((filt, filt[:, -1:]), 1).transpose(1, 2)
            src = torch.cat((tone, noise / 128.0), 0).flatten(1)
            z = torch.stft(src, N, HOP, N, self.window, center=True, return_complex=True)
            harmonic, stochastic = (z * filt).chunk(2, dim=0)
            signal = overlap_add(harmonic + stochastic, self.window)
        return signal, logits


def estimate(s, hz, frequency):
    """The same integrated root and high-band energy ratios as on local targets."""
    p = s.square()
    total = p[:, :, 2:744].sum(-1).clamp_min(1.0e-9)
    root = (p * ((frequency - hz).abs() < 54.0)).sum(-1)
    high = p[:, :, 140:650].sum(-1)
    share = torch.stack((root, high), -1) / total[:, :, None]
    return 10.0 * share.clamp_min(1.0e-6).log10()


def event_targets(c):
    uv, cert, active, bright, rel, flux, corr, fric, inhale = c[:, :, 2:11].split(1, dim=-1)
    # Soft cues for modality, not human phonetic or register labels.
    pitched_air = uv * active * (1.0 - corr) * (0.4 + 0.6 * bright)
    light = (
        uv
        * active
        * smooth((c[:, :, :1] - 530.0) / 320.0)
        * (0.35 + 0.65 * smooth((-rel - 0.055) / 0.28))
    )
    return torch.cat((uv, fric, inhale, pitched_air, light), 2).clamp(0.0, 1.0)


class Student(nn.Module):
    def __init__(self, bank, width=512, layers=6, channels=1024, flow_layers=6):
        super().__init__()
        assert bank.shape == (128, 1025)
        self.register_buffer("bank", bank.float())
        self.ddsp_model = Source(width, layers)
        self.pronunciation = Pronunciation()
        self.reflow_model = RectifiedFlow(
            LYNXNet2(128, 128, n_layers=flow_layers, n_chans=channels), out_dims=128
        )

    def acoustic(self, units, c, acoustic=None, phase=None, excitation_noise=None):
        y, events = self.ddsp_model(units, c, acoustic, phase, excitation_noise)
        with torch.autocast(device_type=y.device.type, enabled=False):
            spectrum = spec(y, self.ddsp_model.window)
            mel = F.linear(spectrum, self.bank).clamp_min(1e-5).log()
        return mel, spectrum, events

    def condition(self, mel, units, c):
        return mel + self.pronunciation(units, c)

    def forward(
        self,
        units,
        c,
        steps=50,
        depth=2.0,
        acoustic=None,
        phase=None,
        excitation_noise=None,
        flow_noise=None,
        *,
        protect=False,
    ):
        hz = register(c[:, :, :1], depth) if acoustic is None else acoustic
        mel, _, _ = self.acoustic(units, c, hz, phase, excitation_noise)
        if not steps:
            return mel
        prior = mel
        mel = self.condition(mel, units, c)
        if flow_noise is not None:
            # Consistent random field on either side of every inference overlap.
            cond = mel.transpose(1, 2)
            value = flow_noise.clone()
            time = value.new_zeros(len(units))
            for _ in range(steps):
                value, time = self.reflow_model.sample_euler(value, time, 1.0 / steps, cond)
            result = self.reflow_model.denorm_spec(value[:, 0].transpose(1, 2))
        else:
            result = self.reflow_model(
                mel, infer_step=steps, method="euler", t_start=0.0, use_tqdm=False
            )
        if protect:
            from .protection import envelope

            centers = (self.bank.argmax(-1).float() * SR / N)[None, None, :]
            result, _ = envelope(result, prior, c, centers)
        return result

    def losses(self, units, features, gt, role):
        c = features[:, :, :11]
        batch = units.size(0)
        device = units.device
        phase = torch.rand(batch, 1, 1, device=device)
        # The sampler already maps the legacy register exercises to their recorded
        # pitch. The reference can now be lower, while every label matches the oscillator.
        req = c[:, :, :1].clamp(48.0, 2100.0)
        acoustic = register(req, 2.0)
        mel, mag, logits = self.acoustic(units, c, acoustic=acoustic, phase=phase)
        hz = c[:, :, 0]
        active = c[:, :, 4]
        uv = c[:, :, 2]
        top = smooth((hz - 720.0) / 285.0)
        teacher = ((role[:, None] >= 6) & (role[:, None] <= 8)).float()
        extra = (role[:, None] == 2).float()
        web = (((role[:, None] >= 3) & (role[:, None] <= 5)) | (role[:, None] >= 9)).float()
        # Restrict borrowed voice identity, treat supplementary real clips as diction only.
        # Outside the teacher's best range the network learns primarily from vetted covers.
        q = features[:, :, 13] * (0.18 + 0.82 * active)
        q = q * (1.0 - 0.88 * extra * uv) * (1.0 - 0.53 * web * (1.0 - top) * (0.4 + 0.6 * uv))
        q = q * (1.0 - teacher * (0.47 * c[:, :, 10] + 0.18 * smooth((420.0 - hz) / 140.0) * uv))
        accent = torch.maximum(articulation(c), onset_gate(c)).squeeze(-1)
        # Do not over-represent isolated hiss or the teacher's weak high notes.
        ref_h1 = features[:, :, 11]
        fragility = uv * top * teacher * smooth((-ref_h1 - 11.0) / 11.0)
        q = q * (1.0 - 0.64 * fragility)
        q = q * (1.0 + 0.45 * uv * top + 0.10 * c[:, :, 9] + 0.62 * accent)
        q = q * (1.0 - 0.63 * (role[:, None] == 10) * uv * (1.0 - accent))
        q = q / (q.mean() + 1.0e-6)

        def weighted(x):
            return (x * q).mean()

        # DDSP spectrum, independent F0 constraint and envelope distillation.
        d = mel - gt
        lspec = weighted(d.square().mean(-1))
        ref = features[:, :, 11:13]
        obs = estimate(mag, req, self.ddsp_model.freq)
        h, fizz = (obs - ref).unbind(-1)
        protect = uv * c[:, :, 3] * smooth((ref[:, :, 0] + 27.0) / 14.0)
        hcost = F.smooth_l1_loss(h, torch.zeros_like(h), beta=1.7, reduction="none")
        lh = weighted(protect * (1.0 + top * 0.75) * hcost * (1.0 + 0.9 * (h < 0.0).float()))
        lair = weighted(
            (0.2 + 0.8 * (1.0 - uv) + 0.45 * c[:, :, 9])
            * F.smooth_l1_loss(fizz, torch.zeros_like(fizz), beta=2.0, reduction="none")
        )
        envelope = F.avg_pool1d(d, 9, stride=4).abs().mean(-1)
        lenv = weighted(envelope * (1.0 + teacher * 0.48))
        levent = weighted(
            F.binary_cross_entropy_with_logits(logits, event_targets(c), reduction="none").mean(-1)
        )
        # Same logit-normal time law as 6.3, sampled directly to reduce variance.
        target = self.reflow_model.norm_spec(gt).transpose(1, 2).unsqueeze(1)
        t = torch.randn(batch, device=device).sigmoid().clamp(0.0001, 0.9999)
        noise = torch.randn_like(target)
        velocity = target - noise
        xt = noise + t[:, None, None, None] * velocity
        local = self.pronunciation(units, c)
        pred = self.reflow_model.velocity_fn(xt, t * 1000.0, (mel + local).transpose(1, 2)).float()
        err = (pred - velocity).squeeze(1).transpose(1, 2)
        lflow = weighted(err.square().mean(-1))

        # Finite differences are taken *within* whole utterances, never across
        # zero-weight padding. Pool neighbouring Mel bins before measuring changes.
        # A slow or missing onset and a spurious short extra burst both cost loss.
        def movement(residual, lag):
            bands = F.avg_pool1d(residual, 8, 8)
            diff = bands[:, lag:] - bands[:, :-lag]
            cost = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.48, reduction="none").mean(-1)
            w = torch.minimum(q[:, lag:], q[:, :-lag])
            edge = torch.maximum(accent[:, lag:], accent[:, :-lag])
            return (cost * w * (0.30 + 1.8 * edge)).mean()

        transition = movement(d, 2) + 0.65 * movement(d, 6)
        # The RF stage was previously free to undo the source's root-band repair.
        # Match the local velocity at the actual sung pitch.
        bins = self.bank.argmax(1).float() * (SR / N)
        kernel = (1.0 - (bins[None, None, :] - req).abs() / 86.0).relu()
        kernel = kernel / kernel.sum(-1, keepdim=True).clamp_min(0.05)
        delta = (err * kernel).sum(-1)
        lroot = weighted(delta.square() * protect * (0.2 + 1.35 * top))
        # Compare the 3-10 kHz contour during consonants and unvoiced events.
        # Work in normalized RF units for scale stability. Never force silence.
        sibilant = err[:, :, 83:113].mean(-1)
        ldetail = weighted(
            (0.2 + accent * 1.7 + c[:, :, 9] * 0.6 + c[:, :, 10] * 0.35) * sibilant.square()
        )
        ldetail = ldetail + 0.32 * movement(err, 3)
        # Vowel shape, octaves and root energy are referenced to the target.
        # An upper partial is only rewarded if that partial occurs in the recording.
        upper = uv * c[:, :, 3] * smooth((hz - 770.0) / 280.0) * smooth((ref[:, :, 0] + 16.0) / 11.0)

        def harmonics(diff):
            partial = bands_at(diff, bins, req)
            shape = partial[:, :, 2:] - partial[:, :, 1:2]
            half = (partial[:, :, 0] - partial[:, :, 1]).relu()
            return (
                F.smooth_l1_loss(shape, torch.zeros_like(shape), beta=0.65, reduction="none").mean(-1)
                + 0.52 * half
            )

        tone = weighted(upper * (harmonics(d) + 0.86 * harmonics(err)))
        # Preserve low-energy stop/fricative -> vowel transitions. Balance the
        # three bands so a bright hiss cannot hide a missing mid-band onset.
        ranges = err[:, :, 32:116].unflatten(-1, (3, 28)).mean(-1)
        articulation_cost = weighted(accent * ranges.square().mean(-1)) + 0.28 * movement(err, 1)
        # Directly supervise the *rapid* part of the local prediction error.
        # Detach its source. This never teaches a broadband gain or an identity
        # shortcut, and remains effective with the initial zero RF readout.
        rapid = F.avg_pool1d(-d.detach(), 4, 4)
        rapid = rapid - average(rapid, 9)
        rapid = rapid - rapid.mean(-1, keepdim=True)
        goal = 0.56 * onset_gate(c) * torch.tanh(rapid * 1.6)
        local_err = F.smooth_l1_loss(F.avg_pool1d(local, 4, 4), goal, beta=0.07, reduction="none").mean(
            -1
        )
        articulation_cost = articulation_cost + 1.1 * weighted(local_err)
        loss = (
            lspec
            + lflow
            + 0.029 * lh
            + 0.016 * lair
            + 0.12 * lenv
            + 0.072 * levent
            + 0.075 * transition
            + 0.065 * lroot
            + 0.18 * ldetail
            + 0.052 * tone
            + 0.14 * articulation_cost
        )
        values = torch.stack(
            (
                loss,
                lspec,
                lflow,
                lh,
                lair,
                lenv,
                levent,
                transition,
                lroot,
                ldetail,
                tone,
                articulation_cost,
            )
        )
        return loss, values.detach()
