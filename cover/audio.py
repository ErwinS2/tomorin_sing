"""Stereo float audio at the native rate of the separation models."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import soxr
from scipy import signal
from scipy.ndimage import gaussian_filter1d

SR = 44100


def fit(x, length):
    if len(x) >= length:
        return x[:length]
    return np.pad(x, [(0, length - len(x))] + [(0, 0)] * (x.ndim - 1))


def ffmpeg(options, data=None):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("未找到 FFmpeg，请将 ffmpeg.exe 所在目录加入 PATH。")
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *options, "-f", "f32le", "-"],
                       input=data, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(p.stderr.decode("utf8", "replace").strip()[:700])
    return np.frombuffer(p.stdout, dtype="<f4").reshape(-1, 2).copy()


def decode(path: Path, start, duration):
    if not path.is_file():
        raise ValueError(f"找不到输入文件 {path}")
    args = ["-ss", str(start), "-i", str(path.resolve()), "-map", "0:a:0"]
    if duration:
        args += ["-t", str(duration)]
    x = ffmpeg([*args, "-ac", "2", "-ar", str(SR), "-af", "aresample=resampler=soxr:precision=28"])
    if len(x) < SR:
        raise ValueError("可用音频不足 1 秒，请检查开始位置和片段长度。")
    if not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-6:
        raise ValueError("音频含无效数值或全段静音。")
    return x


def decode_guide(guide_path, backing_path, start, duration):
    """Use the backing timeline and only trim or silence-pad the guide's tail."""
    guide = decode(guide_path, start, duration)
    backing = decode(backing_path, start, duration)
    delta = abs(len(guide) - len(backing))
    if delta > SR // 10:
        raise ValueError(f"导唱与伴奏所选片段相差 {delta / SR:.4f} 秒，超过 100 毫秒。"
                         "请对齐两轨起点和长度后重试。")
    return fit(guide, len(backing)), backing


def resample(x, src, dst):
    return soxr.resample(x, src, dst, quality="VHQ").astype(np.float32, copy=False)


def preserve_instrumentals(vocals, lead, intervals):
    """Move all estimated voice back to the music in known instrumental passages."""
    for start, end in intervals:
        a = min(round(start * SR), len(vocals))
        b = min(round(end * SR), len(vocals))
        if b <= a:
            continue
        fade = min(round(.15*SR), (b-a)//2)
        mask = np.zeros((b-a, 1), dtype="f")
        if fade:
            ramp = .5+.5*np.cos(np.linspace(0, np.pi, fade))
            if a:
                mask[:fade, 0] = ramp
            if b < len(vocals):
                mask[-fade:, 0] = ramp[::-1]
        vocals[a:b] *= mask
        if lead is not vocals:
            lead[a:b] *= mask


def shift_stereo(x, semitones, *, preserve_formants=False):
    """Feed Rubber Band padded audio and compensate its latency using a leading marker."""
    if not semitones:
        return x
    pre = SR
    padded = np.pad(x, ((pre, pre), (0, 0)))
    marker = SR // 4
    padded[marker] = .75
    filt = f"rubberband=pitch={2**(semitones/12):.12f}:pitchq=quality:channels=together:transients=smooth"
    if preserve_formants:
        filt += ":formant=preserved"
    y = ffmpeg(["-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-af", filt],
               padded.astype("<f4", copy=False).tobytes())
    lag = np.abs(y[:SR//2, 0]).argmax() - marker
    if abs(lag) > SR // 8 or len(y) < pre + lag + len(x):
        raise RuntimeError("移调后的时间对齐失败，请检查 FFmpeg 的 rubberband 滤镜。")
    return y[pre+lag:pre+lag+len(x)].copy()


def shift_solo(y, semitones):
    if not semitones:
        return y
    shifted = shift_stereo(np.column_stack((y, y)), semitones, preserve_formants=True)
    return shifted[:, 0].copy()


def rms10(x, sr=SR):
    hop = sr // 100
    x = np.pad(x, (0, -len(x) % hop))
    return np.sqrt(np.mean(x.reshape(-1, hop)**2, axis=1) + 1e-14)


def loudness(x):
    # Independent copies avoid weighting channels in place.
    return float(pyln.Meter(SR).integrated_loudness(x))


def gain(db):
    return 10 ** (float(db) / 20)


def ride_voice(source, y):
    """Restore phrase dynamics. Soft attenuation during rests keeps VC noise out."""
    y = signal.sosfiltfilt(signal.butter(2, 62, "high", fs=SR, output="sos"), y).astype("f")
    ref = np.sqrt(np.mean(source**2, axis=1))
    a, b = rms10(ref), rms10(y)
    anchor = max(float(np.percentile(a, 97)), .1 * float(a.max()))
    active = a > anchor * .055
    if not np.any(active) or np.max(b[active]) < 1e-6:
        raise ValueError("未生成可用的人声，请检查原音频。")
    a0, b0 = np.median(a[active]), np.median(b[active])
    scale = a0 / max(b0, 1e-6)
    # Low-bandwidth gain riding avoids following the pitch period or individual consonants.
    ratio = np.sqrt((gaussian_filter1d(a*a, 9) + (a0*.04)**2) /
                    (gaussian_filter1d((b*scale)**2, 9) + (a0*.04)**2))
    contour = gaussian_filter1d(np.clip(ratio, .25, 3.0) ** .74, 3)
    gate = np.clip((20*np.log10(gaussian_filter1d(a, 2.5) / anchor + 1e-8) + 52) / 22, 0, 1)
    env = scale * contour * gate**1.5
    grid = (np.arange(len(env))+.5)*(SR//100)
    for i in range(0, len(y), 10*SR):
        chunk = y[i:i+10*SR]
        chunk *= np.interp(np.arange(i, i+len(chunk)), grid, env).astype("f")
    delta = loudness(source) - (loudness(y) + 10*np.log10(2))
    if not np.isfinite(delta):
        raise ValueError("目标人声响度异常。")
    return y * np.float32(gain(np.clip(delta, -10, 10)))


def room(y, amount):
    """A quiet decorrelated stereo tail with 23 ms predelay. The dry stem remains available."""
    result = np.column_stack((y, y))
    if not amount:
        return result
    rng = np.random.default_rng(145)
    t = np.arange(int(.85 * SR)) / SR
    filt = signal.butter(2, [220, 6800], "bandpass", fs=SR, output="sos")
    for c in range(2):
        ir = rng.normal(size=len(t)) * np.exp(-t * 8.4)
        ir[:round(.023*SR)] = 0
        ir = signal.sosfilt(filt, ir)
        ir *= amount / np.linalg.norm(ir)
        result[:, c] += signal.oaconvolve(y, ir.astype("f"))[:len(y)]
    return result


def true_peak(x):
    peak = float(np.max(np.abs(x)))
    # Small overlaps avoid introducing hard artificial edges inside the signal.
    for i in range(0, len(x), SR * 10):
        lo, hi = max(i-4096, 0), min(i+SR*10, len(x))
        block = resample(x[lo:hi+4096], SR, SR*4)
        peak = max(peak, float(np.max(np.abs(block[(i-lo)*4:(hi-lo)*4]))))
    return 20*np.log10(max(peak, 1e-9))


def master(original, backing, voice, vocal_db, ambience):
    wet = room(voice, ambience) * np.float32(gain(vocal_db))
    mix = backing + wet
    if not np.isfinite(mix).all():
        raise ValueError("混音含非有限值。")
    reference = loudness(original)
    peak = true_peak(mix)
    delta = min(reference - loudness(mix), -1.1 - peak)
    mix *= np.float32(gain(delta))
    return mix, wet, {"original_lufs": round(reference, 2), "final_lufs": round(loudness(mix), 2),
                      "mix_gain_db": round(float(delta), 3), "true_peak_dbtp_4x": round(float(peak+delta), 3)}


def save(path, x, final=False):
    if not np.isfinite(x).all():
        raise ValueError(f"{path.name} 中存在无效采样。")
    if final:
        # TPDF dither is only added at the final 24-bit quantization step.
        rnd = np.random.default_rng(14)
        x = x.copy()
        for i in range(0, len(x), SR*10):
            piece = x[i:i+SR*10]
            piece += (rnd.random(piece.shape) - rnd.random(piece.shape)) / 8388608
    sf.write(str(path), x, SR, subtype="PCM_24" if final else "FLOAT")
