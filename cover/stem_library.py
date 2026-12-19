"""FP32 stage cache primitives and read-only replay of historical stem files."""
from contextlib import contextmanager
import hashlib
import json
import os
import time

import numpy as np
import soundfile as sf
from assets import BS, MEL, KARA, ROOT, digest
from .stem_spec import SIZES, OVERLAP, recipe
from . import audio, separate

HOME = ROOT / "分轨库"
SR = audio.SR
NAMES = {BS: "bs", MEL: "mel", KARA: "kara"}


@contextmanager
def exclusive(folder, progress):
    folder.mkdir(exist_ok=True, parents=True)
    if folder.resolve() != folder:
        raise ValueError("分轨目录存在重定向")
    with (folder / ".lock").open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:
                    progress(4, "另一任务正在写这首歌的分轨，等待复用")
                    time.sleep(1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def block(path, shape):
    try:
        data = path.read_bytes()
        if len(data) == shape[0]*8 + 32 and hashlib.sha256(data[32:]).digest() == data[:32]:
            out = np.frombuffer(data, dtype="<f4", offset=32).reshape(shape)
            if np.isfinite(out).all():
                return out
    except OSError:
        pass
    return None


def _read_blocks(length, lo, hi, name, folder, progress, stats):
    """Reconstruct the original sample grid from verified historical blocks."""
    size = SIZES[name]
    edge = size // 2
    positions = [p-edge for p in separate.grid(length, size, OVERLAP)
                 if p-edge < hi and p-edge+size > lo]
    out = np.zeros((hi-lo, 2), dtype="f")
    weight = np.zeros((hi-lo, 1), dtype="f")
    window = np.hanning(size).astype("f")[:, None]
    for i, pos in enumerate(positions, 1):
        path = folder / f"{NAMES[name]}-{pos+edge}.blk"
        v = block(path, (size, 2))
        if v is None:
            raise FileNotFoundError(f"历史分轨缓存缺失或校验失败，无法复核原对照 {path.name}")
        stats["reused"] += 1
        a, b = max(lo, pos), min(hi, pos + size)
        part = slice(a-pos, b-pos)
        out[a-lo:b-lo] += v[part] * window[part]
        weight[a-lo:b-lo] += window[part]
        progress(i, len(positions))
    return out / weight


def saved(folder, key, n):
    try:
        info = json.loads((folder/"记录.json").read_text("utf8"))
        path = folder/"人声.wav"
        if (info["source"] == key and info["recipe"] == folder.name
                and info["frames"] == n and info["sha256"] == digest(path)):
            track, rate = sf.read(path, dtype="float32", always_2d=True)
            if track.shape == (n, 2) and rate == SR and np.isfinite(track).all():
                return track, info
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        pass
    return None, {}


def commit(folder, key, track, **extra):
    tmp = folder / "人声.part.wav"
    audio.save(tmp, track)
    info = dict(source=key, recipe=folder.name, sha256=digest(tmp), frames=len(track), **extra)
    tmp.replace(folder / "人声.wav")
    record = folder / "记录.part"
    record.write_text(json.dumps(info, ensure_ascii=False, indent=2), "utf8")
    record.replace(folder / "记录.json")
    check, _ = saved(folder, key, len(track))
    if check is None or not np.array_equal(check, track):
        raise IOError("完整分轨写入校验失败")


def extract(path, start, duration, lead, device, progress, *, pool=None, cache_only=True):
    """Read an archived evaluation, never generate or update historical files.

    The device and pool parameters remain accepted for old audit scripts. For
    new work call cover.full_separation.extract with the current recipe.
    """
    if not cache_only:
        raise ValueError("历史分轨仅支持只读回放，请使用完整分离生成新分轨")
    key = digest(path)
    folder = HOME / key / recipe()
    if not folder.is_dir() or folder.resolve() != folder:
        raise FileNotFoundError("缺少原始实验分轨缓存，无法复核历史对照")
    song = audio.decode(path, 0, None)
    if digest(path) != key:
        raise ValueError("读取期间原曲已变更")
    lo = round(start*SR)
    hi = min(len(song), lo+round(duration*SR)) if duration is not None else len(song)
    if lo < 0 or hi-lo < SR:
        raise ValueError("可用音频不足 1 秒，请检查片段位置")
    stats = dict(source=key, recipe=folder.name, start_frame=lo, computed=0, reused=0, hit=True)
    total = 3 if lead else 2

    def replay(name, dest, a, b, i):
        def update(done, count):
            progress(6+45*(i+done/count)/total, f"读取历史分轨 {done}/{count}")
        return _read_blocks(len(song), a, b, name, dest, update, stats)

    whole, meta = saved(folder, key, len(song))
    if whole is None:
        a, b = (0, len(song)) if lead else (lo, hi)
        vocals = replay(BS, folder, a, b, 0)
        vocals += replay(MEL, folder, a, b, 1)
        vocals *= .5
        if lead:
            whole = vocals
    else:
        stats.update(full_hit=True, imported=meta.get("imported"), masks=meta.get("masks", []))
    if whole is not None:
        vocals = whole[lo:hi].copy()
    main = vocals
    if lead:
        vkey = hashlib.sha256(whole).hexdigest()
        dest = folder / (recipe((KARA,))+"-"+vkey[:20])
        original, _ = saved(dest, vkey, len(song))
        main = original[lo:hi].copy() if original is not None else replay(KARA, dest, lo, hi, 2)
    progress(51, "历史分轨已读取")
    return song[lo:hi].copy(), vocals, main, stats
