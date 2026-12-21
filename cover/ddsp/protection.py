"""Pre-vocoder support for existing high notes using both predicted spectra."""

import math
import torch
import torch.nn.functional as fn

DECIBEL = math.log(10.0) / 20.0


def ramp(z):
    z = z.clamp(0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def soft(z, n=7):
    return fn.avg_pool1d(z.transpose(1, 2), n, 1, n // 2, count_include_pad=False).transpose(1, 2)


def envelope(mel, prior, c, centers):
    # Stable voice evidence before the current frame, additionally exclude
    # breath attacks, consonants and very short squeals at the current frame.
    hz = c[:, :, :1].clamp(48.0, 2100.0)
    voice = c[:, :, 2:3] * c[:, :, 3:4] * c[:, :, 4:5]
    clean = (1.0 - c[:, :, 9:10]) * (1.0 - c[:, :, 10:11])
    evidence = ramp((voice - 0.45) / 0.45) * ramp((clean - 0.45) / 0.48)
    stable = -fn.max_pool1d(-fn.pad(evidence.transpose(1, 2), (13, 1)), 15, 1).transpose(1, 2)
    # Prefer continuous high notes, roll off at pitch jumps.
    drift = 1200.0 * torch.abs(torch.log2(hz / fn.pad(hz[:, :-2], (0, 0, 2, 0), mode="replicate")))
    gate = stable * ramp((hz - 970.0) / 170.0) * ramp((185.0 - drift) / 105.0)
    # Difference in energy is trustworthy only where BOTH spectra already
    # retain a resolved fundamental. Do not synthesize missing voicing.
    focus = (centers - hz).abs() < (0.045 * hz + 76.0)

    def energy(s):
        z = 2.0 * s
        amount = torch.logsumexp(z, -1, keepdim=True)
        root = torch.logsumexp(z.masked_fill(~focus, -100.0), -1, keepdim=True)
        return (amount / (2.0 * DECIBEL), (root - amount) / (2.0 * DECIBEL))

    raw, raw_share = energy(prior)
    end, share = energy(mel)
    gate = (
        gate * ramp((raw_share + 13.0) / 8.0) * ramp((share + 15.0) / 9.0) * ramp((raw + 12.0) / 13.0)
    )
    gap = ((raw - end - 1.75) * 0.84).clamp(0.0, 8.5)
    amount = soft(soft(gate * gap, 9), 5) * ramp((hz - 960.0) / 65.0) * evidence
    # Hold the strength of existing harmonics, without broadband brightening.
    center = (centers / hz).round().clamp(1.0, 8.0) * hz
    distance = (centers - center).abs()
    support = torch.exp(-0.5 * (distance / (0.039 * centers + 74.0)).square())
    shape = 0.20 + 0.80 * support
    y = mel + amount * shape * DECIBEL
    return y, amount
