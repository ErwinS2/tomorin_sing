"""ContentVec TTA-2x, 10 ms guide cues and 512-sample model alignment.
Adapted from DDSP-SVC 6.3 (yxlllc, MIT, vendor/ddsp_svc/LICENSE).
"""

import numpy as np
from scipy import ndimage, fft
import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.transforms import Resample
from transformers import HubertConfig, HubertModel

BLOCK = 512
SR = 44100
H = SR / BLOCK


class ContentVec(HubertModel):
    def __init__(self):
        config = HubertConfig()
        super().__init__(config)
        self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)

    def encode(self, audio):
        audio = F.pad(audio, (0, max(0, 400 - audio.size(-1))))
        primary = self(audio).last_hidden_state
        delayed = self(F.pad(audio, (160, 0))).last_hidden_state
        pad = delayed.size(1) > primary.size(1)
        if pad:
            primary = F.pad(primary, (0, 0, 0, 1))
        both = torch.cat((delayed, primary), dim=2).reshape(1, -1, primary.size(-1))
        return both[:, 1 : -1 if pad else None, :]


@torch.inference_mode()
def extract(x, device, model_path, progress=None):
    """Overlap the encoder inputs by 129 frames on each side for continuous phrases."""
    model = ContentVec()
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location="cpu"), strict=True)
    model = model.to(device).eval().requires_grad_(False)
    resample = Resample(SR, 16000, lowpass_filter_width=128).to(device)
    count = len(x) // BLOCK
    output = []
    for a in range(0, count, 1024):
        if progress:
            progress(a, count)
        b = min(count, a + 1024)
        left, right = max(0, a - 129), min(count, b + 129)
        audio = torch.as_tensor(x[left * BLOCK : right * BLOCK], device=device)[None]
        units = model.encode(resample(audio))
        grid = torch.arange(right - left, device=device)
        frame = torch.round((BLOCK / SR) / (160 / 16000) * grid).long().clamp_max(units.size(1) - 1)
        part = units[0, frame[a - left : b - left]]
        output.append(part.cpu().float().numpy())
    result = np.concatenate(output)
    if result.shape != (count, 768) or not np.isfinite(result).all():
        raise ValueError("DDSP 内容特征异常")
    return result.astype(np.float16)


def norm(x):
    v = np.std(x[: len(x) // BLOCK * BLOCK].reshape(-1, BLOCK), axis=1)
    # Reproduce the training environment's float64 percentile interpolation on NumPy 2.x.
    gain = float(np.clip(0.25 / max(np.percentile(v.astype(np.float64), 95), 0.001), 0.25, 6.0))
    return x * np.float32(gain), gain


def db(v):
    return 10.0 * np.log10(np.maximum(v, 1.0e-11))


def avg(v, n):
    return ndimage.uniform_filter1d(v, size=n, mode="nearest")


def fit(x, n):
    return np.pad(x[:n], (0, max(0, n - len(x))))


def controls(x, pitch, confidence=None):
    """Uninterpolated voicing and source evidence on the same grid at train and inference."""
    n = len(x) // BLOCK
    x = x[: n * BLOCK]
    t = (np.arange(n) + 0.5) * 100 / H - 0.5
    good = np.flatnonzero(pitch > 0)
    if len(good) < 2:
        raise ValueError("缺少有声基频")
    hz = np.interp(t, good, pitch[good])
    uv = np.interp(t, np.arange(len(pitch)), (pitch > 0).astype(float))
    if confidence is None:
        confidence = (pitch > 0).astype("f")
    cert = np.interp(t, np.arange(len(pitch)), confidence)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (512, 512), mode="reflect"), 1024)[
        ::BLOCK
    ][:n]
    v = np.std(frames, axis=1).astype("f")
    s = np.abs(fft.rfft(frames * np.hanning(1024).astype("f"), axis=1, workers=1)) ** 2
    total = s[:, 2:370].sum(1) + 1.0e-10
    high = s[:, 70:330].sum(1) / total
    lo = s[:, 2:50].sum(1) / total
    bright = ((db(high) + 26) / 22).clip(0.0, 1.0)
    # Source periodicity only, never a sample from the target waveform.
    lags = np.minimum(448, np.rint(SR / hz.clip(95, 1650)).astype(int))
    idx = np.arange(512)[None]
    a = frames[:, 64:576]
    b = frames[np.arange(n)[:, None], idx + 64 + lags[:, None]]
    corr = ((a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1.0e-8)).clip(0.0, 1.0)
    ref = ndimage.maximum_filter1d(avg(v, 7), 93)
    level = db(v * v)
    rel = (level - db(ref**2 + 0.0000001)).clip(-48, 6)
    active = ((level + 65.0) / 25.0).clip(0.0, 1.0) * ((rel + 45.0) / 22.0).clip(0.0, 1.0)
    flux = ((level - np.roll(level, 2)) / 14.0).clip(-1, 1)
    flux[:2] = 0
    quality = np.minimum(cert, 0.7 * corr + 0.3) * uv
    # event targets for the posterior head. Restrict sibilance to stochastic bins.
    free = (1.0 - uv * corr) * active
    fric = free * bright * ((1.0 - lo) * 1.45).clip(0, 1)
    inhale = free * (1.0 - fric) * ((0.82 - avg(corr, 7)) / 0.7).clip(0, 1)
    state = np.stack([uv, quality, active, bright, rel / 48, flux, corr, fric, inhale], 1)
    return np.column_stack([hz, v, state]).astype("f")
