"""Paired continuation of the epoch-20 pilot. Only B sees synthetic vocals."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
from pathlib import Path
import random
import time

from assets import ROOT, digest
from train import require_features
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from training import engine


@dataclass(frozen=True)
class Clip:
    path: str
    frames: int
    midi50: float
    midi90: float
    voiced: float


def _profile(path):
    _, f0, _ = engine._read_clip(path)
    voiced = f0[(f0 >= 85) & (f0 <= 1000)]
    if not voiced.size:
        raise ValueError(f"片段缺少可匹配的基频 {path}")
    notes = 69 + 12 * np.log2(np.percentile(voiced, [50, 90]) / 440)
    return Clip(str(path), len(f0), float(notes[0]), float(notes[1]), len(voiced) / len(f0))


def _match(real, extra):
    """Minimum total cost without replacement, measured on full clips."""
    if not 0 < len(extra) <= len(real):
        raise ValueError("合成片段数必须在 1 和真人片段数之间。")

    def features(clips):
        # A 400 ms difference costs as much as three semitones or 15% voicing.
        return np.array([[c.frames / 40, c.midi50 / 3, c.midi90 / 3, c.voiced / .15]
                         for c in clips])

    difference = features(extra)[:, None, :] - features(real)[None, :, :]
    rows, cols = linear_sum_assignment(np.sum(difference ** 2, axis=2))
    return [(real[j], extra[i]) for i, j in zip(rows, cols)]


def _schedule(real, matches, seed, epoch, steps):
    """Share every crop and common example. A repeats matched real clips."""
    rng = random.Random(seed + epoch)
    common, pairs = list(real), list(matches)
    rng.shuffle(common)
    rng.shuffle(pairs)
    n = len(pairs)
    full_batches = (len(real) + n) // 2
    # Spread the replacements evenly, one per batch. Keep any singleton real.
    positions = {(2*i + 1) * full_batches // (2*n) for i in range(n)}
    # Reserve a different real anchor for each repeated control, even if the
    # final pair falls in the last batch. Both lists have unique members.
    for i, (control, _) in enumerate(pairs):
        if common[i] == control:
            j = (i + 1) % len(common)
            common[i], common[j] = common[j], common[i]
    anchors = iter(zip(common[:n], pairs))
    remaining = common[n:]
    batches = []
    for idx in range(full_batches + (len(real) + n) % 2):
        if idx in positions:
            anchor, (control, synthetic) = next(anchors)
            slots = [(anchor, anchor), (control, synthetic)]
        else:
            slots = [(c, c) for c in remaining[:2]]
            del remaining[:2]
        frames = min(engine.MAX_FRAMES, *(clip.frames for pair in slots for clip in pair))
        crop_rng = random.Random(seed + steps + len(batches))
        batches.append([{"A": a.path, "B": b.path, "frames": frames,
                         "start": crop_rng.randrange(min(a.frames, b.frames) - frames + 1)}
                        for a, b in slots])
    return batches


def _plan(real_paths, extra_paths, state, epochs, lr):
    real = [_profile(p) for p in real_paths]
    extra = [_profile(p) for p in extra_paths]
    pairs = _match(real, extra)
    steps = state["steps"]
    schedule = []
    for epoch in range(state["epoch"], state["epoch"] + epochs):
        batches = _schedule(real, pairs, state["seed"], epoch, steps)
        steps += len(batches)
        schedule.append({"epoch": epoch + 1, "steps": steps, "batches": batches})
    samples = [s for e in schedule for batch in e["batches"] for s in batch]
    total = sum(s["frames"] for s in samples)
    synthetic = sum(s["frames"] for s in samples if s["A"] != s["B"])
    return {
        "seed": state["seed"], "initial_steps": state["steps"], "lr": lr,
        "real_count": len(real), "extra_count": len(extra),
        "real_seconds": sum(c.frames for c in real) / 100,
        "extra_seconds": sum(c.frames for c in extra) / 100,
        "extra_slot_fraction": len(extra) / (len(real) + len(extra)),
        "extra_frame_fraction": synthetic / total, "extra_cropped_seconds": synthetic / 100,
        "matches": [{"A": asdict(a), "B": asdict(b)} for a, b in pairs],
        "schedule": schedule,
    }


def _batch(slots, branch, dev):
    # engine._batch chooses length per branch, which could change the Torch RNG.
    frames = slots[0]["frames"]
    data = []
    for slot in slots:
        wave, f0, phone = engine._read_clip(Path(slot[branch]))
        i = slot["start"]
        j = i + frames
        if j > len(f0) or i < 0 or slot["frames"] != frames:
            raise ValueError("片段与预定裁切不符。")
        data.append((wave[i*engine.HOP:j*engine.HOP], f0[i:j], phone[i:j]))
    wave, f0, phone = (np.stack(x) for x in zip(*data))
    lengths = torch.full((len(slots),), frames, dtype=torch.long, device=dev)
    tensors = [torch.from_numpy(x).to(dev) for x in (wave, f0, phone, engine.quantize(f0))]
    return *tensors, lengths, torch.zeros_like(lengths)


def _checkpoint(path, signature, count, dev):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (saved["signature"] != signature or saved["batch_size"] != 2
            or saved["epoch"] != 20 or saved["offset"] != 0
            or saved["steps"] != 20 * ((count + 1) // 2)):
        raise ValueError("需要匹配原真人训练集的第 20 轮完整断点，批量大小为 2。")
    if (not saved["opt_g"]["state"] or not saved["opt_d"]["state"]
            or saved["rng"] is None or (dev.type == "cuda" and saved["cuda_rng"] is None)):
        raise ValueError("断点缺少优化器或随机状态。")
    return saved


def _rng_hash(dev):
    h = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    if dev.type == "cuda":
        h.update(torch.cuda.get_rng_state(dev).numpy().tobytes())
    return h.hexdigest()


def _write(path, record):
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)


def _run(branch, saved, plan, out, dev, expected_rng):
    from librosa.filters import mel
    start = time.monotonic()
    g = engine.SynthesizerTrnMs768NSFsid(*engine.CONFIG, is_half=False)
    d = engine.MultiPeriodDiscriminatorV2()
    opts = []
    for net, name in ((g, "g"), (d, "d")):
        net.load_state_dict(saved[name], strict=True)
        net.train().to(dev)
        opt = torch.optim.AdamW(net.parameters(), foreach=False)
        opt.load_state_dict(saved["opt_" + name])
        for group in opt.param_groups:
            group["lr"] = plan["lr"]
        opts.append(opt)
    mel_filter = torch.from_numpy(mel(sr=engine.SR, n_fft=engine.FFT, n_mels=125)).to(dev)
    window = torch.hann_window(engine.FFT, device=dev)
    torch.set_rng_state(saved["rng"])
    if dev.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda_rng"], dev)
    del saved
    history, rng = [], [_rng_hash(dev)]
    steps = plan["initial_steps"]
    for epoch in plan["schedule"]:
        losses = []
        for slots in epoch["batches"]:
            batch = _batch(slots, branch, dev)
            losses.append(engine._step(g, d, *opts, batch, window, mel_filter))
            steps += 1
            rng.append(_rng_hash(dev))
            if expected_rng is not None and rng[-1] != expected_rng[len(rng) - 1]:
                raise RuntimeError(f"第 {steps} 步随机状态不一致。")
            if steps % 25 == 0 or steps == epoch["steps"]:
                print(f"{branch} 第 {epoch['epoch']} 轮 · 第 {steps} 步 · G {losses[-1][0]:.3f} "
                      f"· D {losses[-1][1]:.3f}", flush=True)
        history.append({"epoch": epoch["epoch"], "steps": steps,
                        "mean_G_D_mel_KL": np.mean(losses, axis=0).tolist()})
    if expected_rng is not None and rng != expected_rng:
        raise RuntimeError("两组训练的随机状态不一致。")
    model = out / f"{branch}.pth"
    if model.exists() or model.with_suffix(".pth.part").exists():
        raise FileExistsError(model)
    engine._export(model, g, history[-1]["epoch"], steps)
    _write(out / f"{branch}.json", {
        "branch": branch, "device": str(dev), "seconds": time.monotonic() - start,
        "plan_sha256": digest(out / "plan.json"), "model_sha256": digest(model),
        "history": history, "rng_sha256_by_step": rng,
    })
    return rng


def experiment(source, extra, out, epochs, lr, device):
    source, extra, out = source.resolve(), extra.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(f"请选择尚不存在的实验目录 {out}")
    if out.is_relative_to(source) or out.is_relative_to(extra):
        raise ValueError("实验输出须与原模型及训练特征分开。")
    if epochs < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("轮数及学习率须为正数。")
    features, checkpoint = source / "特征", source / "模型" / "resume.pt"
    require_features(features)
    require_features(extra)
    real_paths = sorted((features / "train").glob("*.npz"))
    extra_paths = sorted((extra / "train").glob("*.npz"))
    if not extra_paths:
        raise ValueError("未找到合成片段 train/*.npz。")
    extra_hashes = {digest(p) for p in extra_paths}
    if len(extra_hashes) != len(extra_paths) or any(digest(p) in extra_hashes for p in real_paths):
        raise ValueError("合成片段与原片段或其他合成片段完全相同。")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用。")
    torch.set_num_threads(4)

    def signatures():
        return {"checkpoint": digest(checkpoint), "real": engine._signature(real_paths),
                "extra": engine._signature(extra_paths)}

    hashes = signatures()
    saved = _checkpoint(checkpoint, hashes["real"], len(real_paths), dev)
    plan = _plan(real_paths, extra_paths, saved, epochs, lr)
    plan["sha256"] = hashes
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "plan.json", plan)
    print(f"真人 {len(real_paths)} 条 · 合成 {len(extra_paths)} 条 · B 组裁切后合成占比 "
          f"{plan['extra_frame_fraction']:.2%} · 每组新增 "
          f"{plan['schedule'][-1]['steps'] - saved['steps']} 步", flush=True)
    rng = _run("A", saved, plan, out, dev, None)
    del saved
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if signatures() != hashes:
        raise RuntimeError("训练过程中断点或特征发生变化。")
    # Reopen the original checkpoint, including untouched AdamW moments.
    saved = _checkpoint(checkpoint, hashes["real"], len(real_paths), dev)
    _run("B", saved, plan, out, dev, rng)
    if signatures() != hashes:
        raise RuntimeError("训练过程中断点或特征发生变化。")
    print(f"两组训练完成，逐步随机状态一致。输出目录 {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="从第 20 轮分别微调真人对照 A 与合成扩充 B。")
    parser.add_argument("--source", type=Path, default=ROOT / "训练记录" / "首轮")
    parser.add_argument("--extra", type=Path, required=True, help="包含 train/*.npz 的合成特征目录")
    parser.add_argument("--out", type=Path, required=True, help="尚不存在的输出目录")
    parser.add_argument("--epochs", type=int, default=3, help="新增训练轮数")
    parser.add_argument("--lr", type=float, default=2e-5, help="两组相同的固定学习率")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    experiment(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
