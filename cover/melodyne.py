"""Prepare independent, unshifted vocal and backing WAVs for manual editing."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf


def melodyne_exe() -> Path | None:
    exe = Path(r"C:\Program Files\Celemony\Melodyne 5\Melodyne.exe")
    return exe if exe.is_file() else None


def _blocks(tracks):
    for track in tracks:
        track.seek(0)
    remaining = tracks[0].frames
    while remaining:
        count = min(65536, remaining)
        parts = [track.read(count, dtype="float32", always_2d=True) for track in tracks]
        if any(len(part) != count for part in parts):
            raise ValueError("音频文件不完整，请重新生成分轨。")
        data = parts[0]
        for part in parts[1:]:
            data += part
        if not np.isfinite(data).all():
            raise ValueError("分轨含无效采样，请重新生成。")
        yield data
        remaining -= count


def _fingerprint(tracks, output=None):
    # Hash decoded audio, ignoring the timestamp in libsndfile's PEAK chunk.
    h = hashlib.sha256()
    for samples in _blocks(tracks):
        h.update(samples)
        if output is not None:
            output.write(samples)
    return h.digest()


def _shape(track):
    return track.samplerate, track.channels, track.frames


def _intact(path, shape, expected):
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            return False
        with sf.SoundFile(path) as f:
            return (f.format == "WAV" and f.subtype == "FLOAT" and _shape(f) == shape
                    and _fingerprint([f]) == expected)
    except (OSError, ValueError, sf.SoundFileError):
        return False


def export_pair(folder: Path, dest: Path) -> tuple[Path, Path]:
    """Return original key guide and backing, reusing only intact independent copies."""
    metadata = folder / "处理记录.json"
    if metadata.is_symlink() or not metadata.is_file():
        raise ValueError("缺少有效的处理记录。")
    report = json.loads(metadata.read_text(encoding="utf-8-sig"))
    if not isinstance(report, dict) or not isinstance(report.get("lead_only", False), bool):
        raise ValueError("处理记录格式不正确。")
    lead = report.get("lead_only", False)
    names = ["03_主唱.wav" if lead else "01_原人声.wav", "02_原伴奏.wav"]
    if lead:
        names.append("04_和声.wav")
    title = Path(str(report.get("input") or folder.name)).stem
    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title)[:48].strip(" .") or "歌曲"
    if dest.is_symlink() or dest.is_junction():
        raise ValueError("请将交接文件保存到真实输入目录。")
    dest.mkdir(parents=True, exist_ok=True)
    dest = dest.resolve()
    with ExitStack() as stack:
        tracks = []
        for name in names:
            path = folder / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"缺少有效分轨 {name}。")
            tracks.append(stack.enter_context(sf.SoundFile(path)))
        shape = rate, channels, frames = _shape(tracks[0])
        if (frames < 1 or channels not in (1, 2)
                or any(_shape(f) != shape for f in tracks)
                or report.get("samples_per_channel", frames) != frames
                or report.get("sample_rate", rate) != rate):
            raise ValueError("原始分轨与记录的采样率、声道或长度不匹配。")
        groups = (tracks[:1], tracks[1:])
        hashes = tuple(_fingerprint(group) for group in groups)
        tag = hashlib.sha256(b"".join(hashes) + str(shape).encode()).hexdigest()[:10]
        for attempt in range(1, 10001):
            suffix = "" if attempt == 1 else f"_{attempt}"
            stem = f"{title}_Melodyne_{tag}{suffix}"
            pair = (dest / f"{stem}_导唱.wav", dest / f"{stem}_伴奏.wav")
            if any(p.exists() or p.is_symlink() for p in pair):
                if all(_intact(p, shape, h) for p, h in zip(pair, hashes)):
                    return pair
                continue
            # Exclusive creation prevents overwriting even during concurrent requests.
            written = []
            try:
                for path, group, expected in zip(pair, groups, hashes):
                    with path.open("xb+") as stream:
                        written.append(path)
                        with sf.SoundFile(stream, "w", samplerate=rate, channels=channels,
                                          format="WAV", subtype="FLOAT") as output:
                            if _fingerprint(group, output) != expected:
                                raise ValueError("导出期间原始分轨发生变化，请重试。")
                return pair
            except BaseException as exc:
                for path in written:
                    path.unlink(missing_ok=True)
                if not isinstance(exc, FileExistsError):
                    raise
    raise ValueError("同名导出过多，请整理输入目录。")
