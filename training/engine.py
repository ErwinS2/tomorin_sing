"""Single-device RVC v2 40 kHz F0 fine-tuning for the local renderer.

Architecture, adversarial/feature/mel/KL objectives and hyperparameters follow
RVC-Project/Retrieval-based-Voice-Conversion-WebUI, infer/modules/train/train.py,
infer/lib/train/{losses,mel_processing}.py and configs/v1/40k.json (shared
40 kHz settings). See vendor/rvc/LICENSE for the upstream MIT attribution.
"""
from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cover.voice import quantize
from cover import conditioner
from cover.conditions import acoustic_features
from training.segments import Coverage, SegmentBatch, resolve_policy
from vendor.rvc.commons import slice_segments
from vendor.rvc.models import MultiPeriodDiscriminatorV2, SynthesizerTrnMs768NSFsid

SR, HOP, FFT = 40000, 400, 2048
SEGMENT, MAX_FRAMES = 32, 300
CONFIG = [
    FFT // 2 + 1, SEGMENT, 192, 192, 768, 2, 6, 3, 0.0, "1", [3, 7, 11],
    [[1, 3, 5], [1, 3, 5], [1, 3, 5]], [10, 10, 2, 2], 512, [16, 16, 4, 4],
    109, 256, SR,
]


def _signature(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf8"))
        with path.open("rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def _read_clip(path):
    with np.load(path, allow_pickle=False) as arr:
        wave, f0, phone = (arr[k] for k in ("audio", "f0", "phone"))
    n = f0.size
    if (n < 100 or f0.shape != (n,) or wave.shape != (n * HOP,) or phone.shape != (n, 768)
            or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (wave, f0, phone))
            or np.abs(wave).max() > 1.00001 or f0.min() < 0 or f0.max() >= SR / 2):
        raise ValueError(f"特征长度、精度、振幅或基频无效 {path}")
    return wave, f0, phone


class _ClipCache:
    """Per-run CPU cache. Keep original arrays, never randomized crops or tensors."""

    def __init__(self, limit_mib):
        if limit_mib < 0:
            raise ValueError("特征缓存上限不能为负。")
        self.limit = limit_mib * 2**20
        self.nbytes = 0
        self.entries = {}

    def get(self, path):
        if path in self.entries:
            return self.entries[path]
        clip = _read_clip(path)
        size = sum(a.nbytes for a in clip)
        if self.nbytes + size <= self.limit:
            for a in clip:
                a.flags.writeable = False
            self.entries[path] = clip
            self.nbytes += size
        return clip


def _batch(paths, device, rng, cache=None, history=None, *, conditioned=False):
    read = cache.get if cache is not None else _read_clip
    clips = [read(p) for p in paths]
    frames = min(MAX_FRAMES, min(len(f0) for _, f0, _ in clips))
    selected = []
    conditions = []
    if history is not None:
        history.start_batch()
    for path, (wave, f0, phone) in zip(paths,clips,strict=True):
        start = rng.randrange(len(f0) - frames + 1)
        if history is not None:
            history.register(path, len(f0), start, frames)
        end = start + frames
        selected.append((wave[start * HOP:end * HOP], f0[start:end], phone[start:end]))
        if conditioned:
            conditions.append(acoustic_features(wave, SR, f0)[start:end])
    wave, f0, phone = (np.stack(group) for group in zip(*selected))
    lengths = torch.full((len(paths),), frames, dtype=torch.long, device=device)
    speaker = torch.zeros_like(lengths)
    tensors = [torch.from_numpy(a).to(device, non_blocking=cache is not None)
               for a in (wave, f0, phone, quantize(f0))]
    batch = (*tensors, lengths, speaker)
    if conditions:
        return *batch, torch.from_numpy(np.stack(conditions)).to(device)
    return batch


def _gather_segments(x, starts, size):
    """Batch the reference crops on-device without reading each CUDA index in Python."""
    offsets = torch.arange(size, device=x.device)
    index = starts[:, None, None] + offsets[None, None, :]
    return x.gather(2, index.expand(-1, x.size(1), -1))


def _spectrum(wave, window):
    # This asymmetric STFT convention gives exactly one frame per 400 samples.
    pad = (FFT - HOP) // 2
    padded = F.pad(wave, (pad, pad), mode="reflect")
    bins = torch.stft(padded, FFT, hop_length=HOP, win_length=FFT,
                      window=window, center=False, return_complex=True)
    return (bins.real.square() + bins.imag.square() + 1e-6).sqrt()


def _update(opt, model, loss):
    if not torch.isfinite(loss).item():
        raise FloatingPointError(f"{type(model).__name__} 损失无效，保留上一次成功断点。")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1000., error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)


def _step(g, d, opt_g, opt_d, batch, window, mel_filter, defer=False, coverage=None,
          history=None, spectral_weight=0.):
    wave, f0, phone, pitch, lengths, speaker = batch[:6]
    extra = {"acoustic": batch[6]} if len(batch) == 7 else {}
    spectrum = _spectrum(wave, window)
    segments = None
    if history is not None:
        segments = SegmentBatch(wave, f0, SEGMENT, HOP)
        fake, ids, _, mask, latent = g(phone, lengths, pitch, f0, spectrum, lengths, speaker,
                                      segment_selector=history.select, **extra)
        segments.original = history.originals
    elif coverage is not None and coverage.policy == "high":
        segments = SegmentBatch(wave, f0, SEGMENT, HOP)
        fake, ids, _, mask, latent = g(phone, lengths, pitch, f0, spectrum, lengths, speaker,
                                      segment_selector=segments.select, **extra)
    else:
        fake, ids, _, mask, latent = g(phone, lengths, pitch, f0, spectrum, lengths, speaker, **extra)
    cut = _gather_segments if defer else slice_segments
    real = cut(wave.unsqueeze(1), ids * HOP, SEGMENT * HOP)
    mel_ref = cut(mel_filter @ spectrum, ids, SEGMENT)
    mel_pred = mel_filter @ _spectrum(fake.squeeze(1), window)
    mel = F.l1_loss(mel_ref.clamp_min(1e-5).log(), mel_pred.clamp_min(1e-5).log()) * 45
    _, z_p, m_p, logs_p, _, logs_q = latent
    kl_map = logs_p - logs_q - .5 + .5 * (z_p - m_p).square() * torch.exp(-2 * logs_p)
    kl = (kl_map * mask).sum() / mask.sum()

    def update_discriminator():
        scores_r, scores_f, _, _ = d(real, fake.detach())
        loss = sum((r - 1).square().mean() + f.square().mean()
                   for r, f in zip(scores_r, scores_f))
        _update(opt_d, d, loss)
        return loss.detach()

    loss_d = update_discriminator()
    # Gradients must flow through the discriminator to the generator, but we
    # don't need to allocate discriminator parameter gradients a second time.
    d.requires_grad_(False)
    try:
        _, scores, refs, predictions = d(real, fake)
        adversarial = sum((s - 1).square().mean() for s in scores)
        feature = 2 * sum(F.l1_loss(b, a.detach()) for real_layers, fake_layers in
                          zip(refs, predictions) for a, b in zip(real_layers, fake_layers))
        loss_g = adversarial + feature + mel + kl
        if spectral_weight:
            from training.spectral import multiresolution_loss
            spectral = multiresolution_loss(fake, real)
            loss_g = loss_g + spectral_weight * spectral
        _update(opt_g, g, loss_g)
    finally:
        d.requires_grad_(True)
    if coverage is not None:
        if segments is None:
            segments = SegmentBatch(wave, f0, SEGMENT, HOP)
        coverage.add(segments, ids)
    losses = torch.stack([loss_g.detach(), loss_d, mel.detach(), kl.detach()])
    if spectral_weight:
        losses = torch.cat((losses, spectral.detach().reshape(1)))
    return losses if defer else losses.cpu().numpy()


def _loss_array(losses):
    """Keep the FP32 NumPy reduction order used by legacy logs."""
    if torch.is_tensor(losses[0]):
        return torch.stack(losses).cpu().numpy()
    return np.asarray(losses)


def _load_base(net, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)


def _save(path, state):
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        torch.save(state, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _export(path, g, epoch, steps):
    weight = {k: v.detach().to(device="cpu", dtype=torch.float16)
              for k, v in g.state_dict().items() if not k.startswith("enc_q.")}
    if not all(torch.isfinite(w).all() for w in weight.values()):
        raise FloatingPointError("半精度权重溢出，保留上一次导出。")
    _save(path, {**conditioner.metadata(g), "config": CONFIG, "weight": weight, "version": "v2", "f0": 1,
                 "sr": "40k", "info": f"{epoch} completed epochs, {steps} steps"})


def _schedule(learning_rate, parent, saved=None):
    """An explicit new rate starts its own decay. Preserve legacy schedules on resume."""
    if learning_rate is not None and not (0 < learning_rate <= .001):
        raise ValueError("学习率必须大于 0 且不超过 0.001")
    legacy_offset = parent["epoch"] if parent else 0
    if saved is not None:
        rate = saved.get("base_lr", 1e-4)
        if learning_rate is not None and learning_rate != rate:
            raise ValueError("续训必须保留断点的学习率，调整时请新建训练分支")
        return rate, saved.get("lr_offset", legacy_offset)
    if learning_rate is None:
        return 1e-4, legacy_offset
    return learning_rate, 0


def train(data_dir: Path, output_dir: Path, pretrained_g: Path, pretrained_d: Path, *,
          epochs: int, batch_size: int, save_every: int, device: str,
          resume: bool = False, max_steps: int = 0, seed: int = 2026,
          initialize_from: Path | None = None, learning_rate: float | None = None,
          spectral_weight: float | None = None, on_save=None, conditioning: str | None = None) -> Path:
    """Train to a cumulative epoch count. max_steps caps updates in this invocation."""
    if min(batch_size, epochs, save_every) < 1 or max_steps < 0:
        raise ValueError("轮数、批量和保存间隔必须为正，步数上限不能为负。")
    if resume and initialize_from is not None:
        raise ValueError("从其他数据集初始化与本次续训不可同时使用。")
    mode = os.environ.get("RVC_ENGINE_MODE", "compat")
    if conditioning is not None and conditioning not in conditioner.MODES:
        raise ValueError("不支持的声学条件")
    if mode not in ("compat", "fast"):
        raise ValueError("RVC_ENGINE_MODE 仅支持 compat 或 fast。")
    cache = _ClipCache(int(os.environ.get("RVC_CACHE_MIB", "256"))) if mode == "fast" else None
    requested_policy = os.environ.get("RVC_SEGMENT_POLICY")
    if spectral_weight is not None and not 0 <= spectral_weight <= 10:
        raise ValueError("多尺度频谱损失权重无效")
    policy = resolve_policy(requested_policy)
    partial_coverage = None
    paths = sorted((Path(data_dir) / "train").glob("*.npz"))
    if not paths:
        raise ValueError("未找到 train/*.npz 训练特征。")
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    checkpoint, result = output_dir / "resume.pt", output_dir / "voice.pth"
    if not resume and (checkpoint.exists() or result.exists()):
        raise FileExistsError("已有训练结果，请续训或选择新目录。")
    if resume and not checkpoint.is_file():
        raise FileNotFoundError(f"未找到续训断点 {checkpoint}")
    dev = torch.device(device)
    torch.manual_seed(seed)
    signature = _signature(paths)
    g = SynthesizerTrnMs768NSFsid(*CONFIG, is_half=False)
    d = MultiPeriodDiscriminatorV2()
    epoch = offset = steps = 0
    parent = None
    history_state = None
    previous = "none"
    if resume or initialize_from is not None:
        source = checkpoint if resume else Path(initialize_from)
        saved = torch.load(source, map_location="cpu", weights_only=True)
        previous = conditioner.mode_from(saved)
        if conditioning is None:
            conditioning = previous
        if (resume or previous != "none") and conditioning != previous:
            raise ValueError("断点与声学条件架构不一致")
        if previous != "none":
            conditioner.attach(g, previous)
        if resume:
            policy = resolve_policy(requested_policy, saved)
            saved_weight = saved.get("spectral_weight",0.)
            if spectral_weight is not None and spectral_weight != saved_weight:
                raise ValueError("续训必须保留频谱损失权重")
            spectral_weight = saved_weight
            if policy == "coverage":
                history_state = saved["window_history"]
            if (saved["signature"], saved["batch_size"], saved["seed"]) != (signature, batch_size, seed):
                raise ValueError("续训需要相同的训练集、批量大小与随机种子。")
            epoch, offset, steps = saved["epoch"], saved["offset"], saved["steps"]
            if offset:
                partial_coverage = saved.get("segment_coverage")
            parent = saved.get("parent")
        else:
            if saved["offset"] or saved["epoch"] < 1:
                raise ValueError("更换训练集需要已完成整轮的完整训练断点。")
            with source.open("rb") as stream:
                parent = dict(sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                              signature=saved["signature"], epoch=saved["epoch"], steps=saved["steps"])
            if "anchor" in saved:
                parent["anchor"] = saved["anchor"]
            if "segment_policy" in saved:
                parent["segment_policy"] = saved["segment_policy"]
            print(f"从第 {parent['epoch']} 轮初始化。新数据集从第 1 轮计数。", flush=True)
        g.load_state_dict(saved["g"])
        d.load_state_dict(saved["d"])
    else:
        _load_base(g, pretrained_g)
        _load_base(d, pretrained_d)
    conditioned = conditioning not in (None, "none")
    if conditioned and previous == "none":
        conditioner.attach(g, conditioning)
    # Keep generator, STFT, discriminator and KL in FP32. No scaler state is
    # needed and intermediate KL exponentials can't overflow FP16.
    g.train().to(dev)
    d.train().to(dev)
    base_lr, lr_offset = _schedule(learning_rate, parent, saved if resume else None)
    base_params = (p for name, p in g.named_parameters() if not name.startswith("enc_p.acoustic."))
    opt_g, opt_d = [torch.optim.AdamW(params, lr=base_lr, betas=(.8, .99),
                                    eps=1e-9, foreach=False) for params in (base_params, d.parameters())]
    # Attach the extra parameter group after importing a legacy optimizer,
    # but before restoring an optimizer that already contains the group.
    if previous != "none":
        opt_g.add_param_group({"params": g.enc_p.acoustic.parameters(),
                               "lr_factor": conditioner.LR_FACTOR})
    if resume or initialize_from is not None:
        opt_g.load_state_dict(saved["opt_g"])
        opt_d.load_state_dict(saved["opt_d"])
        torch.set_rng_state(saved["rng"])
        if dev.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], dev)
        del saved
    if conditioned and previous == "none":
        opt_g.add_param_group({"params": g.enc_p.acoustic.parameters(),
                               "lr_factor": conditioner.LR_FACTOR})
    spectral_weight = spectral_weight or 0.
    history = None
    if policy == "coverage":
        from training.window_history import WindowHistory
        history = WindowHistory(SEGMENT,history_state)
    if epoch >= epochs:
        _export(result, g, epoch, steps)
        return result

    from librosa.filters import mel
    mel_filter = torch.from_numpy(mel(sr=SR, n_fft=FFT, n_mels=125)).to(dev)
    window = torch.hann_window(FFT, device=dev)
    initial = steps
    print(f"RVC v2 F0 40k · {dev} FP32 · {len(paths)} 条 · batch {batch_size} · 已训练 {steps} 步",
          flush=True)
    if cache is not None:
        print(f"批量裁剪与延迟统计 · CPU 特征缓存上限 {cache.limit / 2**20:g} MiB", flush=True)
    print(f"320 ms 训练窗口策略 · {policy}", flush=True)
    while epoch < epochs:
        order = paths.copy()
        random.Random(seed + epoch).shuffle(order)
        losses = []
        coverage = Coverage(policy, partial_coverage)
        partial_coverage = None
        lr = base_lr * .999875 ** (epoch + lr_offset)
        for opt in (opt_g, opt_d):
            for group in opt.param_groups:
                group["lr"] = lr * group.get("lr_factor", 1.)
        while offset < len(order):
            chunk = order[offset:offset + batch_size]
            rng = random.Random(seed + steps)
            if conditioned:
                batch = _batch(chunk, dev, rng, cache, history, conditioned=True)
            elif history is not None:
                batch = _batch(chunk, dev, rng, cache, history)
            elif cache is None:
                batch = _batch(chunk, dev, rng)
            else:
                batch = _batch(chunk, dev, rng, cache)
            options = dict(history=history,spectral_weight=spectral_weight) if history is not None or spectral_weight else {}
            losses.append(_step(g, d, opt_g, opt_d, batch, window, mel_filter, cache is not None, coverage, **options))
            steps += 1
            offset += len(chunk)
            if steps == initial + 1 or steps % 25 == 0:
                last = _loss_array(losses[-1:])[0]
                print(f"第 {epoch + 1}/{epochs} 轮 · {offset}/{len(order)} 条 · 第 {steps} 步"
                      f" · G {last[0]:.3f} · D {last[1]:.3f}", flush=True)
                if steps % 25 == 0 and dev.type == "cuda" and os.environ.get("RVC_THERMAL_GUARD") == "1":
                    from training.thermal import pause_if_hot
                    pause_if_hot()
            if max_steps and steps - initial >= max_steps:
                break
        stop = bool(max_steps and steps - initial >= max_steps)
        mean_g, mean_d, mean_mel, mean_kl, *aux = _loss_array(losses).mean(axis=0)
        if aux:
            print(f"多尺度频谱损失 {aux[0]:.5f} × {spectral_weight:g}",flush=True)
        if history is not None:
            print("累计局部窗口覆盖",history.summary(),flush=True)
        counts = coverage.state()
        print(f"第 {epoch + 1}/{epochs} 轮 · {offset}/{len(order)} 条 · G {mean_g:.3f}"
              f" · D {mean_d:.3f} · Mel {mean_mel:.3f} · KL {mean_kl:.3f} · LR {lr:.7g}"
              f" · {policy} 窗口 {counts['windows']} 条 · C5+ {counts['c5_frames']/100:.2f} 秒"
              f"（同随机数均匀取段 {counts['uniform_c5_frames']/100:.2f} 秒）"
              f" · 可倾斜 {counts['eligible']} 条 · 改选 {counts['changed']} 条", flush=True)
        if offset == len(order):
            epoch += 1
            offset = 0
        if stop or epoch == epochs or epoch % save_every == 0:
            _save(checkpoint, {
                **conditioner.metadata(g),
                "parent": parent,
                "base_lr": base_lr, "lr_offset": lr_offset,
                "segment_policy": policy, "segment_coverage": counts,
                "window_history": history.state() if history is not None else None,
                "spectral_weight": spectral_weight,
                "epoch": epoch, "offset": offset, "steps": steps, "seed": seed,
                "batch_size": batch_size, "signature": signature,
                "g": g.state_dict(), "d": d.state_dict(),
                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
            })
            _export(result, g, epoch, steps)
            if on_save is not None:
                on_save(result, epoch, steps, offset, history.summary() if history is not None else None)
            print(f"已保存第 {steps} 步的断点和推理权重 {result}", flush=True)
        if stop:
            break
    return result
