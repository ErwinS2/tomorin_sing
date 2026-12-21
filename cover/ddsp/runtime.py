"""Phase-continuous 44.1 kHz inference on the requested note, with bounded gain recovery."""

from contextlib import contextmanager

import numpy as np
from scipy import ndimage
import torch

from vendor.ddsp_svc.vocoder import load_model
from .features import BLOCK, H, avg, db, norm, fit, controls, extract
from .acoustic import Student, register


def load_models(paths, device):
    state = torch.load(paths["singer.pt"], map_location="cpu", weights_only=True)
    if state["bank"].shape != (128, 1025):
        raise ValueError("DDSP 频谱配置不匹配")
    model = Student(state["bank"])
    model.load_state_dict(state, strict=True)
    if sum(p.numel() for p in model.parameters()) != 55615634:
        raise ValueError("DDSP 模型架构不匹配")
    model = model.requires_grad_(False).eval().to(device)
    del state
    vocoder, config = load_model(paths["vocoder/model.ckpt"], device=device)
    if not (
        config.pc_aug
        and vocoder.mini_nsf
        and config.hop_size == BLOCK
        and vocoder.upp == 64
        and config.sampling_rate == 44100
    ):
        raise ValueError("需要 44.1 kHz PC-NSF 声码器")
    return model, vocoder.requires_grad_(False).eval()


@contextmanager
def precision(device):
    # The evaluation used TF32 for CUDA and full float32 on CPU.
    if device != "cuda":
        yield
        return
    matmul = torch.backends.cuda.matmul
    old = matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        yield
    finally:
        matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def ramp(x):
    t = x.clip(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def cutpoints(c):
    n = len(c)
    level = avg(c[:, 1] ** 2, 15)
    b = [0]
    while n - b[-1] > 1290:
        l = b[-1] + 655
        r = min(n - 224, b[-1] + 1140)
        b.append(l + int(np.argmin(level[l:r] * (1 + c[l:r, 2]))))
    return b + [n]


def phase_start(target):
    # Match the integrated phase of the 6.3 comb exciter, including a linear glide.
    s = target.double() / 44100.0
    ds = torch.nn.functional.pad(s[:, 1:] - s[:, :-1], (0, 0, 0, 1))
    increments = s * 512.0 + 256.5 * ds
    return torch.nn.functional.pad(
        increments.cumsum(dim=1)[:, :-1].remainder(1.0), (0, 0, 1, 0)
    ).float()


def decode(generator, mel, hz, left, whole):
    end = left + hz.shape[1]
    # The mini-NSF oscillator lives at the second upsampling stage, before the last 8x.
    src = whole[..., left * generator.upp : end * generator.upp]
    out = generator(mel.transpose(1, 2), hz[:, :, 0], excitation=src).flatten()
    if out.numel() != hz.shape[1] * BLOCK:
        raise ValueError("声码器输出长度不匹配")
    return out


def offset_gain(y, ref, c, actual, acoustic):
    """Measure the loss caused by independent excitation, bounded broadband recovery only."""
    active = c[:, 4] * c[:, 2]
    gap = (actual / acoustic.clip(1.0) - 1.0).clip(min=0)
    keep = ramp(gap / 0.065) * active
    a = avg(np.mean(y.reshape(-1, BLOCK) ** 2, 1), 7)
    b = avg(np.mean(ref.reshape(-1, BLOCK) ** 2, 1), 7)
    deficit = db((b + 0.00004) / (a + 0.00004))
    reliable = np.minimum(1.0, avg(keep, 7) + 0.15) * ramp((db(a) + 50.0) / 20.0)
    lift = avg(deficit.clip(0.0, 2.6) * keep * reliable, 7)
    return lift.astype("f"), deficit


def sample_gain(db_values):
    return np.exp(
        (np.log(10.0) / 20.0)
        * np.interp(
            np.arange(len(db_values) * BLOCK, dtype="f") / BLOCK - 0.5,
            np.arange(len(db_values)),
            db_values,
        )
    ).astype("f")


def quiet_gate(c):
    # Preserve brief consonants before and after a phrase. Never inject the source.
    volume = c[:, 1]
    edge = ndimage.maximum_filter1d(volume, 9, mode="nearest")
    g = avg(ramp((db(edge * edge) + 66.0) / 19.0), 5)
    return g.astype("f")


@torch.inference_mode()
def synth(model, v, u, c, device, *, seedcode=2026, protect=True, progress=None):
    steps, depth = 50, 2.0
    assert len(c) == len(u) and u.shape[1] == 768 and c.shape[1] == 11
    n = len(c)
    rng = torch.Generator(device=device).manual_seed(seedcode)
    controls_gpu = torch.as_tensor(c, dtype=torch.float32, device=device)[None]
    hz = controls_gpu[:, :, :1]
    acoustic = register(hz, depth)
    origin = phase_start(hz.clamp(48.0, 2100.0))
    # Chunk boundaries are invisible to the random inputs and both oscillators.
    excitation = torch.randn(1, n, BLOCK, device=device, generator=rng)
    flow_init = torch.randn(1, 1, 128, n, device=device, generator=rng)
    gen = v
    full_sine = gen.fastsinegen(hz[:, :, 0])
    ref_sine = gen.fastsinegen(acoustic[:, :, 0])
    out = np.zeros(n * BLOCK, dtype="f")
    comparison = np.zeros_like(out)
    weights = np.zeros_like(out)
    bounds = cutpoints(c)
    a = acoustic[0, :, 0].cpu().numpy()
    y = c[:, 0]
    for j, (start, finish) in enumerate(zip(bounds, bounds[1:])):
        if progress:
            progress(j, len(bounds) - 1)
        l = max(0, start - 142)
        r = min(n, finish + 142)
        left = max(0, start - 9)
        right = min(n, finish + 9)
        w = np.ones((right - left) * BLOCK, dtype="f")
        if left:
            w[: 18 * BLOCK] = np.sin(np.linspace(0.0, np.pi / 2, 18 * BLOCK)) ** 2
        if right < n:
            w[-18 * BLOCK :] = np.cos(np.linspace(0.0, np.pi / 2, 18 * BLOCK)) ** 2
        region = slice(l, r)
        pred = model(
            torch.as_tensor(u[region].astype("f"), device=device)[None],
            controls_gpu[:, region],
            steps=steps,
            acoustic=acoustic[:, region],
            phase=origin[:, l : l + 1],
            excitation_noise=excitation[:, region],
            flow_noise=flow_init[:, :, :, region],
            protect=protect,
        )
        assert pred.size(1) == r - l
        wav = decode(v, pred, hz[:, region], l, full_sine)
        if np.max(y[region] - a[region]) > 0.2:
            # Counterfactual for loudness measurement only, never blended into the output.
            ref = decode(v, pred, acoustic[:, region], l, ref_sine)
        else:
            ref = wav
        cut = slice((left - l) * BLOCK, (right - l) * BLOCK)
        target = slice(left * BLOCK, right * BLOCK)
        out[target] += wav[cut].float().cpu().numpy() * w
        comparison[target] += ref[cut].float().cpu().numpy() * w
        weights[target] += w

    if np.abs(weights - 1.0).max() >= 1.0e-5 or not np.isfinite(out).all():
        raise ValueError("高音生成重叠区异常")
    gain, loss = offset_gain(out, comparison, c, y, a)
    out *= sample_gain(gain)
    gate = quiet_gate(c)
    out *= np.interp(np.arange(len(out), dtype="f") / BLOCK - 0.5, np.arange(n), gate).astype("f")
    upper = (y >= 1000.0) & (c[:, 3] > 0.60) & (c[:, 4] > 0.72)
    report = dict(
        steps=steps,
        depth=depth,
        restore=True,
        protect=bool(protect),
        independent=round(float(upper.sum() / H), 3),
        Hz1100_anchor=float(register(hz.new_full((1, 9, 1), 1100.0), depth)[0, 4, 0]),
        max_lift=float(gain.max()),
        median_lift=float(np.median(gain[upper])) if upper.any() else 0.0,
        median_loss=float(np.median(loss[upper])) if upper.any() else 0.0,
        seed=seedcode,
        cutpoints=bounds,
    )
    return out, report


def calibrate(y, reference):
    """One global gain. Preserve inter-phrase dynamics."""

    def level(x):
        n = len(x) // BLOCK
        return np.percentile(np.std(x[: n * BLOCK].reshape(n, BLOCK), axis=1).astype(np.float64), 90)

    # Very sparse guides can have silent 90th percentiles.
    a, b = level(reference), level(y)
    if a < 1.0e-5 or b < 1.0e-5:
        a, b = np.std(reference), np.std(y)
    if a < 1.0e-7 or b < 1.0e-7 or not np.isfinite(y).all():
        raise ValueError("可用人声过少，无法对齐响度")
    factor = float(np.clip(a / b, 0.045, 16.0))
    return y * np.float32(factor), factor


@torch.inference_mode()
def render(guide, x16, pitch, semitones, device, paths, *, protect=True, seed=2026, progress=None):
    """Return raw calibrated audio, corrected guide F0 and a provenance record."""
    from cover.stage06_infer import refine_pitch

    if guide.ndim != 2 or len(guide) < 4410 or not np.isfinite(guide).all():
        raise ValueError("DDSP 需要有效的双声道导唱")
    refined, changes = refine_pitch(x16, pitch)
    reference = guide.mean(axis=1).astype("f")
    x, gain = norm(fit(reference, (len(reference) + BLOCK - 1) // BLOCK * BLOCK))
    c = controls(x, refined)
    c[:, 0] *= 2 ** (semitones / 12.0)

    def tick(start, width):
        if not progress:
            return None
        return lambda n, total: progress(start + int(width * n / max(1, total)), 100)

    with precision(device):
        u = extract(x, device, paths["pytorch_model.bin"], tick(0, 24))
        if progress:
            progress(24, 100)
        model, generator = load_models(paths, device)
        y, report = synth(
            model, generator, u, c, device, seedcode=seed, protect=protect, progress=tick(28, 72)
        )
    y, factor = calibrate(y[: len(reference)], reference)
    if progress:
        progress(100, 100)
    report.update(
        calibration=factor,
        input_gain=gain,
        refined_events=len(changes),
        semitones=semitones,
        actual_f0_limit_hz=2100.0,
    )
    return y, refined, report


def finish(dry, reference, pitch, refined, semitones, *, lift=True, support=True):
    """Same dry signal chain as the listening candidate before the studio mix."""
    from cover.voice_body import lift_voice
    from cover.voice_dynamics import enhance
    from .support import compensate

    if lift:
        dry = lift_voice(dry, pitch, enabled=True)
    # Only three aggregate constants from the approved dynamics calibration.
    profile = dict(thickness=2.222, contrast=4.371575, relative=1.5691)
    dry, body = enhance(dry, reference, pitch, semitones, profile=profile)
    info = {"enabled": bool(support)}
    if support:
        dry, change = compensate(dry, reference, refined * 2 ** (semitones / 12.0))
        info.update(change)
    if dry.shape != (len(reference),) or not np.isfinite(dry).all():
        raise ValueError("DDSP 干声长度或电平异常")
    return dry, body, info
