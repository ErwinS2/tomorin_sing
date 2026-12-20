"""Offline Ugamii extraction and independently selectable vocal-only passes.

Ugamii patches torch.istft, audio-separator and precision globals. Keep them in
a short-lived process so the parent can continue using the regular RVC stack.
"""
from collections import deque
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from assets import ROOT, digest
from training import sep_fetch as fetch, sep_post as post
from training.gpu_slot import gpu_task

HOME = ROOT / "分轨库" / "ugamii"
PACKAGES = ROOT / ".cache" / "sep3pkgs"
CONTEXT = 24
CODE = {
    "cli.py": "6f22dc67b7fee2276bfed6ce3c8c9ee0921da1591f3d20e4bdce0c33a5c02192",
    "ensemble.py": "9f71a6123b5b74db407f284dc9e50f7777328f8af689a088817a9a2baa82515c",
    "msst_patch.py": "acf441664bea31d63e83c2e8e5e48e4b6f46db640082d5af5507fff151db70c8",
}
_PREFIX = "UG7_PROGRESS "


def _post_stages(lead, dereverb):
    return ([post.LEAD] if lead else []) + ([post.DRY] if dereverb else [])


def separators(lead, dereverb):
    return [Path(s["filename"]).stem for s in fetch.specs()] + _post_stages(lead, dereverb)


def available(lead=True, dereverb=True):
    """Fast presence check for the studio. Verify hashes before loading weights."""
    try:
        if not (PACKAGES / "audio_separator" / "separator" / "separator.py").is_file():
            return False
        if not all((fetch.UPSTREAM / f).is_file() for f in CODE):
            return False
        models = fetch.specs()
        return (len(models) == 7 and
                all((fetch.CHECKPOINTS / s["filename"]).stat().st_size == s["ckpt_bytes"]
                    and (fetch.CHECKPOINTS / s["yaml"]).stat().st_size > 0 for s in models) and
                all((post.HOME / f).stat().st_size > 0 for stage in _post_stages(lead, dereverb)
                    for f in post.FILES[stage][1]))
    except (OSError, ValueError, KeyError, SyntaxError, StopIteration):
        return False


def recipe(lead=True, dereverb=True, device="cuda"):
    """Content/version identity independent of the original BS + Mel library."""
    params = ["ugamii-stft-v1", fetch.COMMIT, CODE, str(device), 44100, CONTEXT,
              "overlap2-tta0-shift1", "native_fp16" if str(device) == "cuda" else "fp32",
              [[s["ckpt_sha256"], s["yaml_sha256"]] for s in fetch.specs()]]
    for name in _post_stages(lead, dereverb):
        params.append([name, "fp32-hann4", post.FILES[name][1]])
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]


def _check(signal, frames):
    import numpy as np
    if (signal.shape != (frames, 2) or signal.dtype != np.float32
            or not np.isfinite(signal).all()):
        raise ValueError("分离输出无效，声道、精度或帧数不匹配")


@contextmanager
def _thermal_guard(device):
    # Honor an explicit opt-out. Avoid changing subsequent RVC jobs.
    enable = device == "cuda" and "RVC_THERMAL_GUARD" not in os.environ
    if enable:
        os.environ["RVC_THERMAL_GUARD"] = "1"
    try:
        yield
    finally:
        if enable:
            os.environ.pop("RVC_THERMAL_GUARD", None)


@gpu_task
def extract(path, start, duration, lead, device, progress, *, dereverb=True, cache=True):
    """Return aligned stereo song, vocals, wet main, RVC guide and cache stats."""
    import numpy as np
    from . import audio, stem_library as library

    device = str(device)
    if device not in ("cpu", "cuda"):
        raise ValueError("七模型分离仅支持 CPU 或 CUDA")
    path = Path(path)
    key = digest(path)
    original = audio.decode(path, 0, None)
    if digest(path) != key:
        raise ValueError("读取期间原曲已变更")
    sr = audio.SR
    lo = round(start * sr)
    hi = len(original) if duration is None else min(len(original), lo + round(duration * sr))
    if start < 0 or hi - lo < sr:
        raise ValueError("可用音频不足 1 秒，请检查片段位置")
    left, right = max(0, lo - CONTEXT * sr), min(len(original), hi + CONTEXT * sr)
    full = left == 0 and right == len(original)
    song = original if full else original[left:right].copy()
    del original
    stats = dict(source=key, recipe=recipe(lead, dereverb, device), start_frame=lo,
                 context_frames=[left, right], computed=0, reused=0, stages={})
    folder = HOME / key / f"{left}-{right}"
    total = 7 + int(lead) + int(dereverb)
    steps = 0

    def stage(x, name, title, count, stage_id):
        nonlocal steps
        dest = folder / stage_id
        # Key every pass to its exact input, including the surrounding music.
        fingerprint = hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
        out = library.saved(dest, fingerprint, len(x))[0] if cache else None
        hit = out is not None
        stats["stages"][name] = dict(recipe=stage_id, hit=hit)

        def update(fraction, label):
            progress(6 + 45 * (steps + count * fraction) / total, label)

        if hit:
            stats["reused"] += 1
            update(1, "复用分轨 · " + title)
        else:
            update(0, title)
            if name == "seven":
                out = _seven(x, device, update)
            else:
                out = post.separate_stage(x, name, device, lambda i, n: update(i/n, f"{title} {i}/{n}"))
            _check(out, len(x))
            if cache:
                dest.mkdir(exist_ok=True)
                library.commit(dest, fingerprint, out)
            stats["computed"] += 1
            update(1, title + " · 完成")
        steps += count
        return out

    lock = library.exclusive(folder, progress) if cache else nullcontext()
    with lock, _thermal_guard(device):
        vocals = stage(song, "seven", "Ugamii 七模型融合", 7, recipe(False, False, device))
        main = stage(vocals, post.LEAD, "分离主唱与和声", 1, recipe(True, False, device)) if lead else vocals
        dry = stage(main, post.DRY, "去混响与回声", 1, stats["recipe"]) if dereverb else main
    stats["hit"] = stats["computed"] == 0
    stats["full_hit"] = stats["hit"] and full
    if lo != left or hi != right:
        crop = slice(lo-left, hi-left)
        song = song[crop].copy()
        vocals = vocals[crop].copy()
        main = main[crop].copy() if lead else vocals
        dry = dry[crop].copy() if dereverb else main
    return song, vocals, main, dry, stats


def _seven(song, device, update):
    """Do not add the isolated packages or vendor CLI to the RVC process."""
    import numpy as np

    env = dict(os.environ, TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", HF_HUB_OFFLINE="1",
               PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    env.pop("AUDIO_SEPARATOR_MODEL_DIR", None)
    env.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    scratch = ROOT / ".cache"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ug7-", dir=scratch) as tmp:
        root = Path(tmp)
        np.save(root / "input.npy", song, allow_pickle=False)
        # extract() owns the GPU slot until this child exits. The worker must
        # not acquire it again across the process boundary.
        command = [sys.executable, "-m", "cover.full_separation", tmp, device]
        tail = deque(maxlen=15)
        fraction = 0.
        with subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            try:
                for line in proc.stdout:
                    if line.startswith(_PREFIX):
                        fraction, label = json.loads(line[len(_PREFIX):])
                        update(fraction, label)
                    elif line.strip():
                        tail.append(line.strip())
                        if line.startswith("GPU "):
                            update(fraction, line.strip())
                if proc.wait():
                    raise RuntimeError("七模型离线分离失败\n" + "\n".join(tail)[-1600:])
            finally:
                if proc.poll() is None:
                    proc.terminate()
        return np.load(root / "vocals.npy", allow_pickle=False)


def _blend(stems, weights, frames, device, *, block=1024):
    """Ugamii complex64 STFT sum. Hold one weighted spectrum, never a 7-track stack.

    Blocks start on the original 512-sample grid. A full FFT of real context
    on each side covers both the analysis and overlap-add synthesis windows.
    """
    import numpy as np
    import torch

    fft, hop = 2048, 512
    win = torch.hann_window(fft, periodic=True, device=device)
    bins = fft // 2 + 1
    if weights.shape != (7, bins) or weights.dtype != np.float32:
        raise ValueError("Ugamii 融合权重不匹配")
    stride = block * hop
    # One complex spectrum costs ~4 times a stereo float waveform. For long
    # songs, back it with a temporary file instead of committing more RAM.
    shape = (frames // hop + 1, 2, bins)
    large = np.prod(shape) * 8 > 512 * 2**20
    with tempfile.TemporaryFile(dir=ROOT / ".cache") if large else nullcontext() as tmp:
        accum = (np.empty(shape, dtype=np.complex64) if tmp is None
                 else np.memmap(tmp, mode="w+", dtype=np.complex64, shape=shape))
        for i, (x, weight) in enumerate(zip(stems, weights, strict=True)):
            _check(x, frames)
            for a in range(0, shape[0], block):
                b = min(a + block, shape[0])
                left = max(0, a * hop - fft)
                chunk = x[left:min(frames, b * hop + fft)]
                inp = torch.from_numpy(np.ascontiguousarray(chunk.T)).to(device)
                spec = torch.stft(inp, fft, hop, window=win, return_complex=True)
                skip = a - left // hop
                part = spec[..., skip:skip+b-a].cpu().numpy().transpose(2, 0, 1)
                if i == 0:
                    np.multiply(part, weight, out=accum[a:b])
                else:
                    accum[a:b] += part * weight
                del spec, inp, part, chunk
            del x
        out = np.empty((frames, 2), dtype=np.float32)
        for start in range(0, frames, stride):
            end = min(start + stride, frames)
            left, right = max(0, start - fft), min(frames, end + fft)
            z = accum[left//hop:right//hop+1].transpose(1, 2, 0)
            spec = torch.from_numpy(np.ascontiguousarray(z)).to(device)
            y = torch.istft(spec, fft, hop, window=win, length=right-left)
            out[start:end] = y[:, start-left:end-left].cpu().numpy().T
        del accum, z
    return out


def _emit(fraction, label):
    print(_PREFIX + json.dumps([fraction, label]), flush=True)


def _demix(inst, song, index, label, device):
    import numpy as np
    from training import thermal

    if inst.torch_device.type != device or not inst.is_roformer:
        raise RuntimeError(f"分离设备或网络类型错误 {label}")
    inst.roformer_overlap_override = 2
    inst.roformer_tta_mode, inst.enable_roformer_tta, inst.roformer_bigshifts = 0, False, 1
    if hasattr(inst.model_run, "match_input_audio_length"):
        inst.model_run.match_input_audio_length = True
    # Report each patched MSST forward without changing the overlap-add grid.
    chunk = inst.model_data["audio"]["chunk_size"]
    stride = chunk // 2
    padding = 2 * (chunk - stride)
    n = len(song) + (padding if len(song) > padding else 0)
    total = (n + stride - 1) // stride
    done = 0

    def report(*_):
        nonlocal done
        done += 1
        _emit((index + min(done/total, .99))/7, f"{label} · {done}/{total}")
        if device == "cuda" and done % 2 == 0:
            thermal.pause_if_hot(block=True)

    hook = inst.model_run.register_forward_hook(report)
    try:
        split = inst.demix(song.T.copy())
    finally:
        hook.remove()
    if isinstance(split, dict):
        vocals, = (v for k, v in split.items() if k.lower() in ("vocal", "vocals"))
    else:
        if inst.model_data_cfgdict.training.target_instrument.lower() not in ("vocal", "vocals"):
            raise ValueError("分离输出不是人声")
        vocals = split
    return np.ascontiguousarray(vocals.T, dtype=np.float32)


def _worker(tmp, device):
    import gc
    import logging
    import numpy as np
    from training import thermal

    for filename, sha in CODE.items():
        if not fetch.valid(fetch.UPSTREAM / filename, sha):
            raise ValueError(f"Ugamii 代码校验失败 {filename}")
    sys.path[:0] = [str(fetch.UPSTREAM), str(PACKAGES)]
    import torch
    import cli as ug
    import ensemble
    from audio_separator.separator import Separator
    from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator

    ug.patch_audio_separator()
    ug.install_offline_patch()
    if not MDXCSeparator._ugamii_msst_demix or not Separator._ugamii_offline_patched or len(ug.MODELS) != 7:
        raise RuntimeError("Ugamii 离线推理配置未生效")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ug.register_models_in_audio_separator(tmp, tmp, offline=True)
    sep = Separator(output_dir=str(tmp), model_file_dir=str(tmp), output_format="WAV",
                    normalization_threshold=1., amplification_threshold=0., use_soundfile=True,
                    use_native_fp16=device == "cuda", log_level=logging.WARNING)
    song = np.load(tmp / "input.npy", allow_pickle=False, mmap_mode="r")
    _check(song, len(song))

    def predictions():
        for index, spec in enumerate(ug.MODELS):
            label = f"七模型 {index+1}/7 · {spec['label']}"
            _emit(index / 7, label)
            if device == "cuda":
                thermal.pause_if_hot(block=True)
            ckpt, cfg = (fetch.CHECKPOINTS / spec[k] for k in ("filename", "yaml"))
            if not fetch.valid(ckpt, spec["ckpt_sha256"]) or not fetch.valid(cfg, spec["yaml_sha256"]):
                raise ValueError(f"模型或配置校验失败 {ckpt.name}，请运行 python -m training.sep_fetch")
            # The loader requires the sanitized YAML next to the checkpoint.
            # Only the read-only checkpoint may be hard-linked to our copy.
            dest = tmp / ckpt.name
            shutil.copyfile(cfg, tmp / cfg.name)
            ug.sanitize_roformer_yaml(tmp / cfg.name)
            try:
                dest.hardlink_to(ckpt)
            except OSError:
                shutil.copyfile(ckpt, dest)
                if not fetch.valid(dest, spec["ckpt_sha256"]):
                    raise IOError("模型副本校验失败")
            sep.load_model(dest.name)
            dest.unlink()
            x = _demix(sep.model_instance, song, index, label, device)
            sep.model_instance = None
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            yield x
            del x

    vocals = _blend(predictions(), ensemble.get_ensemble_weights(), len(song), device)
    _check(vocals, len(song))
    np.save(tmp / "vocals.npy", vocals, allow_pickle=False)


def _watch_parent():
    # Only the launcher holds the write end. Cancellation in the studio kills
    # the RVC process directly, so its finally blocks cannot reap this worker.
    # Never block on a Windows CRT descriptor. Torch and subprocess probes
    # also inspect stdin during startup and must not wait for our monitor.
    if os.name == "nt":
        import ctypes
        import msvcrt
        import time
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
        peek = ctypes.windll.kernel32.PeekNamedPipe
        while peek(handle, None, 0, None, None, None):
            time.sleep(.5)
    else:
        os.read(sys.stdin.fileno(), 1)
    os._exit(1)


if __name__ == "__main__":
    import threading
    threading.Thread(target=_watch_parent, daemon=True).start()
    _worker(Path(sys.argv[1]), sys.argv[2])
