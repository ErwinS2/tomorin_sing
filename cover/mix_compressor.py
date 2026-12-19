"""Optional, loudness-matched mono vocal compression before reverb and mastering."""
import shutil
import subprocess

import numpy as np

from . import audio


def _threshold_db(dry):
    # A relative threshold makes the same preset usable on quiet and hot stems.
    hop = audio.SR // 10
    blocks = dry[:len(dry)//hop*hop].reshape(-1, hop)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1, dtype=np.float64))
    active = rms[rms > rms.max() * audio.gain(-30)]
    if not active.size:
        return None
    strong_db = 20 * np.log10(np.percentile(active, 90))
    return float(np.clip(strong_db - 1.75, -60, 0))


def _compress(dry, threshold_db):
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("人声压缩需要安装 FFmpeg。")
    effect = (f"acompressor=threshold={audio.gain(threshold_db):.12g}:ratio=2:knee=2:"
              "attack=20:release=120:detection=rms:makeup=1:mix=1")
    args = [executable, "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(audio.SR),
            "-ac", "1", "-i", "-", "-af", effect, "-f", "f32le", "-"]
    result = subprocess.run(args, input=dry.astype("<f4", copy=False).tobytes(), capture_output=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError("人声压缩失败 " + result.stderr.decode("utf8", "replace")[:400])
    if len(result.stdout) != dry.size * 4:
        raise RuntimeError("压缩后的人声采样长度发生变化。")
    wet = np.frombuffer(result.stdout, dtype="<f4")
    if not np.isfinite(wet).all():
        raise RuntimeError("压缩后的人声含无效采样。")
    return wet


def compress_vocal(dry, *, report=None):
    """Return a 44.1 kHz float32 stem at the input LUFS. Preserve float headroom."""
    dry = np.asarray(dry, dtype="f")
    if dry.ndim != 1 or not dry.size or not np.isfinite(dry).all():
        raise ValueError("人声压缩需要非空且采样有效的单声道干声。")
    # Integrated loudness requires at least one 400 ms block.
    if len(dry) < 4 * audio.SR // 10 or not np.any(dry):
        return dry.copy()
    threshold = _threshold_db(dry)
    before = audio.loudness(dry)
    if threshold is None or not np.isfinite(before):
        return dry.copy()
    wet = _compress(dry, threshold)
    after = audio.loudness(wet)
    if not np.isfinite(after):
        raise RuntimeError("压缩后的人声响度无效。")
    if report is not None:
        report.update(threshold_db=round(threshold, 4), ratio=2, attack_ms=20, release_ms=120,
                      detection="rms", knee_db=6.02, makeup_db=round(before-after, 4))
    return wet * np.float32(audio.gain(before - after))
