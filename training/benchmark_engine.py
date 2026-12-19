"""Read-only RVC benchmark. CPU measures batches only. CUDA runs disposable FP32 steps."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import statistics
import time

import numpy as np
import torch

from train import require_features
from assets import verified
from training import engine as e
from training.rounds import _checked, _record


def _chunks(paths, seed, batch_size):
    order = paths.copy()
    random.Random(seed).shuffle(order)
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def _cpu_cycle(chunks, cache, seed, checksum=False):
    h = hashlib.sha256()
    for step, paths in enumerate(chunks):
        batch = e._batch(paths, torch.device("cpu"), random.Random(seed + step), cache)
        if checksum:
            for t in batch:
                h.update(memoryview(t.numpy()).cast("B"))
    return h.hexdigest()


def _cpu(chunks, args):
    # Verify every byte, including the last unpaired clip. Warm the OS cache for both.
    cache = e._ClipCache(args.cache_mib)
    sha = _cpu_cycle(chunks, None, args.seed, True)
    if _cpu_cycle(chunks, cache, args.seed, True) != sha:
        raise AssertionError("缓存前后训练输入发生变化")
    times = {"compat": [], "fast": []}
    for i in range(args.repeats):
        for mode in (("compat", "fast") if i % 2 == 0 else ("fast", "compat")):
            start = time.perf_counter()
            _cpu_cycle(chunks, cache if mode == "fast" else None, args.seed)
            times[mode].append(round((time.perf_counter() - start) * 1000, 3))
    return dict(input_sha256=sha, batches=len(chunks), cached=len(cache.entries),
                cache_mib=round(cache.nbytes / 2**20, 2), epoch_loader_ms=times,
                median_ms={k: statistics.median(v) for k, v in times.items()})


def _hash_tensors(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _gpu_trial(mode, chunks, args, weights):
    """One fresh model per trial. Hashing, allocations and warmup are outside timing."""
    from librosa.filters import mel
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    g = e.SynthesizerTrnMs768NSFsid(*e.CONFIG, is_half=False)
    d = e.MultiPeriodDiscriminatorV2()
    for net, checkpoint in zip((g, d), weights):
        e._load_base(net, checkpoint)
        net.train().to(dev)
    opts = [torch.optim.AdamW(net.parameters(), lr=1e-4, betas=(.8, .99), eps=1e-9,
                              foreach=mode == "foreach") for net in (g, d)]
    filt = torch.from_numpy(mel(sr=e.SR, n_fft=e.FFT, n_mels=125)).to(dev)
    window = torch.hann_window(e.FFT, device=dev)
    cache = e._ClipCache(args.cache_mib) if mode != "compat" else None
    # Same NPZ files and crops in every trial. Emulate a warm epoch for the cache.
    _cpu_cycle(chunks, cache, args.seed)
    losses = []
    for i, paths in enumerate(chunks):
        if i == args.warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        batch = e._batch(paths, dev, random.Random(args.seed + i), cache)
        losses.append(e._step(g, d, *opts, batch, window, filt, cache is not None))
    history = e._loss_array(losses)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    result = dict(mode=mode, ms_step=round(duration * 1000 / args.steps, 2),
                  allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                  reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
                  losses=history.tolist())
    result["rng_sha256"] = _hash_tensors([torch.get_rng_state(), torch.cuda.get_rng_state()])
    result["weights_sha256"] = _hash_tensors(
        tensor for model in (g, d) for tensor in model.state_dict().values())
    result["moments_sha256"] = _hash_tensors(
        state[k] for opt in opts for state in opt.state.values()
        for k in ("step", "exp_avg", "exp_avg_sq"))
    return result


def _cuda(chunks, args):
    if not torch.cuda.is_available():
        raise ValueError("CUDA 不可用")
    if len(chunks) < args.warmup + args.steps:
        raise ValueError("样本不足，请减小批量或步数")
    chunks = chunks[:args.warmup + args.steps]
    weights = [verified("pretrained_v2/f0" + k + "40k.pth") for k in "GD"]
    runs = []
    for i in range(args.repeats):
        for mode in (args.modes if i % 2 == 0 else reversed(args.modes)):
            gc.collect()
            torch.cuda.empty_cache()
            rec = _gpu_trial(mode, chunks, args, weights)
            ref = runs[0] if runs else rec
            if ref["rng_sha256"] != rec["rng_sha256"]:
                raise AssertionError("GPU 比较的随机序列不一致")
            rec["same_weights"] = rec["weights_sha256"] == ref["weights_sha256"]
            rec["same_moments"] = rec["moments_sha256"] == ref["moments_sha256"]
            rec["max_loss_delta"] = float(np.max(np.abs(np.asarray(rec["losses"]) - ref["losses"])))
            runs.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != "losses"}), flush=True)
    medians = {m: statistics.median(r["ms_step"] for r in runs if r["mode"] == m) for m in args.modes}
    return dict(gpu=torch.cuda.get_device_name(), median_ms_step=medians, runs=runs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", default="纯净微调")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", default=2026, type=int)
    p.add_argument("--batch", default=2, type=int)
    p.add_argument("--cache-mib", default=256, type=int)
    p.add_argument("--warmup", default=2, type=int)
    p.add_argument("--steps", default=6, type=int)
    p.add_argument("--repeats", default=2, type=int)
    p.add_argument("--modes", nargs="+", choices=("compat", "fast", "foreach"),
                   default=["compat", "fast"])
    args = p.parse_args()
    if min(args.batch, args.warmup, args.steps, args.repeats) < 1 or args.cache_mib < 0:
        p.error("批量、预热、计时步数和重复次数必须为正，缓存不能为负")
    if args.modes[0] != "compat" or len(set(args.modes)) != len(args.modes):
        p.error("请先指定 compat，各模式只指定一次")
    torch.set_num_threads(2)
    root = _checked(_record(args.record) / "特征", True)
    require_features(root)
    paths = [_checked(path) for path in sorted((root / "train").glob("*.npz"))]
    info = dict(args=vars(args), torch=torch.__version__, signature=e._signature(paths))
    chunks = _chunks(paths, args.seed, args.batch)
    report = _cuda(chunks, args) if args.device == "cuda" else _cpu(chunks, args)
    print(json.dumps({**info, **report}, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
