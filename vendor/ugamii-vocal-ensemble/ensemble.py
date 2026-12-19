#!/usr/bin/env python3
"""
Per-Frequency Complex STFT Vocal Blender, Residual Instrumental & Audio I/O
===========================================================================
Handles audio decoding/resampling, per-frequency-bin complex STFT blending
across the ensemble models, and float64 residual instrumental subtraction.
"""

from __future__ import annotations

import base64
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf


# Compressed delta-2 encoded per-frequency-bin unity-gain weight matrix W_i(f)
# matching the model order defined in cli.py (shape: [num_models, 1025]).
_NUM_MODELS = 7
_NUM_BINS = 1025
_VOCAL_WEIGHTS_B64 = (
    "eNplWwecFUXyrp6ZlzezmegSFRUwgOlAQVBAxFNUgoQzAmLCnEXhxHyemTs9UBAMd2cARQmKIEgSkCxIWhbYXTbvyzPT/69r"
    "5r1d7s/8XtiZfh2qqqu++qqZ3IXowZeIrulN9HhHorMvItp9JVGTTtRZ2NJDuZmPHptRutK44mAH+18Zl9I/aAHdRRvEo6Kb"
    "/a6tUzF1p7Pw6kBtiOgBe5Y9XvQTO+UuuVselREZkwmZxHud/EP+Jrfw/cmUFX3B+Is+T0y1E7SPjtvPUoOcJSfQJiqXK+R0"
    "tLzQMzc51XxYH4XeT8p58nrRz14n1sthMkdbZV6iTZJXySz9x8QV+q3yLRmirXJJBkUn1wzJnmAXiOdoFAXooKzEtVJeTU/S"
    "HPm27E3bZF8aTmfTHrlG7pFb5QX0Pn0pt0siQVIKUp/OO9H/3iP+y5ap5xL/1Du5bVVrjZx7znPN/Zb6J1r9rb61/Fb1peSk"
    "k0GWtKXTt+pT50vjS7jjEmaRumS6LbktNPeVmqNMtyXyUhYVQmenUVt8+tGiWVbLcujmd+jld3kA30/KMFoGqIDaUXu0LaBs"
    "/I64V0q/UuuwXSnYPE5qNU6r1JyF27KlnfNdycBZo8bvLXImSEG1s6TVapUivT4j3bvmjujMJNXWPkUzlP6dzp96Wss2j2Tz"
    "SPYpY2inyDw1J2cVdlp3qc+UJci0NFKyT82MyAPZ5+GVRT58lxgxJptw1csGGZV+SLkNnudQBp4bZOLJcXlQHpbHZBXrJIZe"
    "gpRJ+dBdidtGzVy9+/DLYirCexA9J/HbRvzmJHSrflvLI0jpxdM86F21MzArZXEW9niAR26Dvv0skzDaH5cnsH+P4f0k+opg"
    "xcp28mENbfDpxwp03PGiHzXzQtxtg6c5GMFPIbx70FMSPYV5jQ2yRlZgLVWyGX3VYl6VuHMSTwRa51EpLK2MetL5fPWiTujN"
    "Q1HMYqfcIH+Wq+U6+Svss4YtMxPrV2370ZnUEesuxO874Dft8czEbOvRfzV+e0BukxvlJvicAxi9Fr/dK9+wf7Ev9Lytd6W/"
    "y2/MJ2PbkhFtsXem8Re5NPmmNUw/S3vMukGuFMNprdxDTfSszLBi5oX0vlglCrV9dn97rjggfzKHynyjh55n5VuTtQc9RTQo"
    "2jGxWl/k3UQXmPV0hm+8+Di+I7ncXiV/J138Q0629ohJvo1GhR2P/SN2rdzrLfR2h6GUyVfM3fZ88YFYYo2OHZGXZnXxVoS1"
    "yC/2TM9gETeH6EO872h+OS/5kDlNCFppZRlj9WnWUvs/9sv2pUYHfXbsldhftf3eZrEz9kW8yLjWP9/3vbYlsdD6SptqDkx8"
    "qQ8zKsx7k4torf6FfpN2bvKOWFv7IWOQfq15XeJx2uV7S/8ieb/1qHaP6E6LRXfZ36qyNthPe17wzE9+nbjN/pP1KNX7b/Cu"
    "tQusgvjX8YVigrhPu1u/QFwrQtrPon2iznpCKNvNgm6CsAkd9pkNLRW59qxh7yirUrZgw4pz8TQL2jJI2VUG/lb247znsV8K"
    "w1ZOsBVW4L0BVh5Ab+2g77b4dKzQy7YewdXIdhXDX3G8N2IUEz4ogJFzeNcF0dbCs3p5RO6FJSmr2IJrq9wBqyrnUU7AQlS0"
    "UvvcRE9qdyR55yawe5QdN+Mzib/V2nJw5bPFF8D2usEez+QoWMAry8WaBOxX2aK61P7JhpV2Rque8L5FmJFGarYmjxLFyHHe"
    "zQapPZ6NXeHhHdqMtYfxLC5Vb5XYQ8pT78RrP/ZnA1ooD+VjGapd1Blz6QwpleGzB2LnGdQVd4sw0wzIQFAcv0hItXczWQMB"
    "9ltx3pXHWRLVLAf4uPgHcolssuYcrS5tqBzY9VPv09V/1/6uXawtEW/4cvVnoi8nb6WbaAyNpGE0gPpitN6eh/SuiQ3JrjyH"
    "9tBXO/ZL6mqPHarkk0Of+bZH5nn6+B86bup9tSneJ4wFdYOte8rOtOurliS/zBwdLfc30+vVX+pf2as93bXH/WeLR73/aTp0"
    "dG7G5rxXI1psjxia8YicFrxXX39iT/jhjL/qRYnRuVsiQ5tO+O72a3rX+l7yZm26PlfzQoo94FEaIcUiaPJJOl8+RhH2iAd8"
    "N4uPq0PBbZC1wZeKtalPjaOM7kYB3Y00Ih1dRSuskIq+Wvpey2dLbKBW8VxvFY987EFPAIcMoBth38rCM/EkDI3sh/f6Ddcf"
    "7MGaYNV5kOPpkPWZeD8N8s2BLk1orBbeulweglVU4DoKTTawrfp4HWp+HuwsP7SuPLXarQGMEYN1qt8d4b1WD9vw4nl76gL7"
    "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"
)

_CACHED_WEIGHTS: np.ndarray | None = None


def get_ensemble_weights(num_bins: int = _NUM_BINS) -> np.ndarray:
    """
    Returns the per-frequency-bin complex STFT weight matrix W_i(f) of shape
    (num_models, num_bins) satisfying exact algebraic unity gain:
        sum_i W_i(f) == 1.0  at every bin f.
    """
    global _CACHED_WEIGHTS
    if _CACHED_WEIGHTS is None:
        raw = zlib.decompress(base64.b64decode(_VOCAL_WEIGHTS_B64))
        inits = struct.unpack_from(f"<{_NUM_MODELS}i", raw, 0)
        d2 = struct.unpack_from(f"<{_NUM_MODELS * (_NUM_BINS - 1)}h", raw, 4 * _NUM_MODELS)
        mat = [0.0] * (_NUM_MODELS * _NUM_BINS)
        idx = 0
        for i in range(_NUM_MODELS):
            p1 = inits[i]
            p2 = inits[i]
            row_off = i * _NUM_BINS
            mat[row_off] = p1 / 100000.0
            for f in range(1, _NUM_BINS):
                v = d2[idx] + 2 * p1 - p2
                idx += 1
                p2 = p1
                p1 = v
                mat[row_off + f] = v / 100000.0
        arr = np.asarray(mat, dtype=np.float64).reshape(_NUM_MODELS, _NUM_BINS)
        arr = np.clip(arr, 0.0, None)
        arr /= np.sum(arr, axis=0, keepdims=True)
        _CACHED_WEIGHTS = arr.astype(np.float32)

    w_all = _CACHED_WEIGHTS
    if num_bins != _NUM_BINS:
        x_old = np.linspace(0.0, 1.0, _NUM_BINS, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num_bins, dtype=np.float64)
        w_interp = np.stack([np.interp(x_new, x_old, w_all[i].astype(np.float64)) for i in range(_NUM_MODELS)], axis=0)
        w_interp = np.clip(w_interp, 0.0, None)
        w_interp /= np.sum(w_interp, axis=0, keepdims=True)
        return w_interp.astype(np.float32)
    return w_all


def load_stereo(path: Path) -> tuple[np.ndarray, int]:
    """Reads an audio file as float32 stereo (N, 2) plus sample rate."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    return audio, int(sr)


def save_stereo(path: Path, audio: np.ndarray, sr: int, subtype: str = "FLOAT") -> None:
    """
    Saves stereo audio without whole-track attenuation:
      - Internal stages use 32-bit IEEE FLOAT (zero truncation/clipping).
      - Integer PCM exports clip isolated >1.0 transients instead of scaling the song down.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    out_arr = np.asarray(audio, dtype=np.float32)
    if subtype != "FLOAT":
        out_arr = np.clip(out_arr, -1.0, 1.0)
    sf.write(str(path), out_arr, sr, subtype=subtype)


def atomic_save_stereo(path: Path, audio: np.ndarray, sr: int, subtype: str) -> None:
    """Writes audio atomically via a temporary file in the target directory."""
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    try:
        save_stereo(tmp, audio, sr, subtype=subtype)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def prepare_working_input(
    input_audio: Path,
    work_dir: Path,
    target_sr: int = 44100,
) -> tuple[Path, int, str, bool]:
    """
    Decodes the input audio once into a 32-bit IEEE Float 44.1 kHz stereo WAV:
      - 44.1 kHz WAV/FLAC: lossless read via libsndfile (zero resampling).
      - Other sample rates (48/88.2/96/192 kHz): float64 Kaiser (beta=14.0)
        polyphase anti-aliasing resampling.
      - Formats unsupported by libsndfile (e.g. .m4a/.aac): decoded via ffmpeg.
    Returns (working_wav_path, orig_sr, auto_export_subtype, input_changed).
    """
    orig_sr = target_sr
    export_subtype = "PCM_24"
    try:
        info = sf.info(str(input_audio))
        orig_sr = int(info.samplerate)
        if any(k in info.subtype for k in ("FLOAT", "DOUBLE", "PCM_32")):
            export_subtype = "FLOAT"
    except Exception:
        pass

    st = input_audio.stat()
    input_sig = f"{st.st_size}:{st.st_mtime_ns}"
    cached_wav = work_dir / f"_input_44k_fp32_{input_audio.stem}.wav"
    done_flag = cached_wav.with_name(cached_wav.name + ".done")
    if cached_wav.is_file() and cached_wav.stat().st_size > 0 and done_flag.is_file():
        if done_flag.read_text(encoding="utf-8").strip() == input_sig:
            return cached_wav, orig_sr, export_subtype, False

    try:
        audio64, sr = sf.read(str(input_audio), dtype="float64", always_2d=True)
        orig_sr = int(sr)
        if audio64.shape[1] == 1:
            audio64 = np.repeat(audio64, 2, axis=1)
        elif audio64.shape[1] > 2:
            audio64 = audio64[:, :2]
        if sr != target_sr:
            from scipy import signal

            g = int(np.gcd(sr, target_sr))
            audio64 = signal.resample_poly(
                audio64, target_sr // g, sr // g, axis=0, window=("kaiser", 14.0)
            )
        y = audio64.astype(np.float32)
    except Exception as sf_err:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(
                f"Could not decode {input_audio.name} with libsndfile ({sf_err}) and `ffmpeg` was not found in PATH."
            ) from sf_err
        work_dir.mkdir(parents=True, exist_ok=True)
        decoded_tmp = work_dir / f"_ffmpeg_decode_{input_audio.stem}.wav"
        try:
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(input_audio),
                    "-ac",
                    "2",
                    "-ar",
                    str(target_sr),
                    "-c:a",
                    "pcm_f32le",
                    str(decoded_tmp),
                ],
                check=True,
            )
            y, _ = load_stereo(decoded_tmp)
        finally:
            decoded_tmp.unlink(missing_ok=True)

    atomic_save_stereo(cached_wav, y, target_sr, subtype="FLOAT")
    done_flag.write_text(input_sig + "\n", encoding="utf-8")
    return cached_wav, orig_sr, export_subtype, True


def stft_stereo(audio: np.ndarray, sr: int, n_fft: int = 2048) -> np.ndarray:
    """
    Batched stereo STFT via PyTorch GPU/CPU (periodic Hann, hop=n_fft//4,
    center=True, normalized=False), with identical SciPy fallback.
    """
    hop = n_fft // 4
    try:
        import torch

        for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
            try:
                dev = torch.device(dev_name)
                t_aud = torch.from_numpy(np.ascontiguousarray(audio.T, dtype=np.float32)).to(dev)
                win = torch.hann_window(n_fft, periodic=True, device=dev)
                z = torch.stft(
                    t_aud,
                    n_fft=n_fft,
                    hop_length=hop,
                    win_length=n_fft,
                    window=win,
                    center=True,
                    normalized=False,
                    return_complex=True,
                )
                return z.cpu().numpy()
            except Exception:
                continue
    except Exception:
        pass

    from scipy import signal

    win_np = signal.windows.hann(n_fft, sym=False)
    scale = float(np.sum(win_np))
    z0 = signal.stft(audio[:, 0], fs=sr, window=win_np, nperseg=n_fft, noverlap=n_fft - hop)[2] * scale
    z1 = signal.stft(audio[:, 1], fs=sr, window=win_np, nperseg=n_fft, noverlap=n_fft - hop)[2] * scale
    return np.stack([z0, z1], axis=0)


def istft_stereo(z: np.ndarray, sr: int, length: int, n_fft: int = 2048) -> np.ndarray:
    """Batched stereo iSTFT matching `stft_stereo()` conventions bit-for-bit."""
    hop = n_fft // 4
    try:
        import torch

        for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
            try:
                dev = torch.device(dev_name)
                t_z = torch.from_numpy(np.ascontiguousarray(z, dtype=np.complex64)).to(dev)
                win = torch.hann_window(n_fft, periodic=True, device=dev)
                rec = torch.istft(
                    t_z,
                    n_fft=n_fft,
                    hop_length=hop,
                    win_length=n_fft,
                    window=win,
                    center=True,
                    normalized=False,
                    length=length,
                )
                return rec.cpu().numpy().T.astype(np.float32)
            except Exception:
                continue
    except Exception:
        pass

    from scipy import signal

    win_np = signal.windows.hann(n_fft, sym=False)
    inv_scale = 1.0 / float(np.sum(win_np))
    _, r0 = signal.istft(z[0] * inv_scale, fs=sr, window=win_np, nperseg=n_fft, noverlap=n_fft - hop)
    _, r1 = signal.istft(z[1] * inv_scale, fs=sr, window=win_np, nperseg=n_fft, noverlap=n_fft - hop)
    return np.stack([r0[:length], r1[:length]], axis=1).astype(np.float32)


def blend_vocals(vocal_paths: list[Path], out_path: Path, n_fft: int = 2048) -> tuple[np.ndarray, int]:
    """
    Combines the ensemble's vocal model outputs using the per-frequency-bin
    complex STFT weight matrix W_i(f), saving a 32-bit FLOAT WAV to out_path.
    """
    loaded = [load_stereo(p) for p in vocal_paths]
    sr = loaded[0][1]
    min_len = min(len(a[0]) for a in loaded)
    arrs = [a[0][:min_len] for a in loaded]

    z_stack = np.stack([stft_stereo(a, sr, n_fft=n_fft) for a in arrs], axis=0)
    num_bins = z_stack.shape[2]
    w_use = get_ensemble_weights(num_bins)
    if len(vocal_paths) != w_use.shape[0]:
        raise ValueError(f"Expected {w_use.shape[0]} vocal stems for blend, got {len(vocal_paths)}")

    z_out = np.sum(z_stack * w_use[:, None, :, None], axis=0)
    rec = istft_stereo(z_out, sr, min_len, n_fft=n_fft)
    atomic_save_stereo(out_path, rec, sr, subtype="FLOAT")
    return rec, sr


def compute_residual_instrumental(mix_path: Path, vocals_audio: np.ndarray) -> np.ndarray:
    """Computes exact unity-gain residual instrumental (`Mix - Vocals`) in float64."""
    mix_aud, _ = load_stereo(mix_path)
    n = min(len(mix_aud), len(vocals_audio))
    return (mix_aud[:n].astype(np.float64) - vocals_audio[:n].astype(np.float64)).astype(np.float32)
