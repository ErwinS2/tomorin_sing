"""Plan gestures on the original time axis and return only in-clip training cues.

The frozen 163 clips are the only target material. No out-of-clip waveform,
phonetic vector, or energy trace is returned. The optional cache contains F0 only.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import signal

from assets import ASSETS, ROOT, digest, verified
from cover import audio, voice

FEATURES = ROOT / "训练记录/新训163/特征"
CACHE = ROOT / "训练记录/架构05-声源与乐句/上下文"
MATERIALS = ROOT / "训练素材"
RECEIPT = "84bca25104537826a7326c740d1012eb4a37f9e8ac9c2e40c1759b91d96d5870"


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _frame(seconds):
    value = round(100 * seconds)
    if value < 0 or abs(100 * seconds - value) > 1e-5:
        raise ValueError("切点未对齐到 10 毫秒")
    return value


@dataclass(frozen=True)
class _Cut:
    name: str
    start: int
    end: int
    sha: str


def _source(item):
    """Identify a clean track and its origin, never the raw mix used to make it."""
    if "source_sha256" not in item:
        return MATERIALS / item["file"], item["sha256"], 0
    name = item["metadata"].get("source_file")
    if name:
        # Only accept the original isolated track. Another copy of a music mix
        # from a different stem directory is not a replacement.
        return MATERIALS / "候选" / name, item["source_sha256"], 0
    if "stem_file" in item:
        candidates = [(ROOT / item["stem_file"]).with_suffix(".json")]
    else:
        folder = MATERIALS / "真人新候选/分轨"
        candidates = folder.glob(item["bvid"] + "_*.json")
    found = []
    for path in candidates:
        if not path.is_file():
            continue
        m = _read(path)
        if (m["source"] != item["source_sha256"] or m["url"] != item["url"] or
                m["start"] > item["offset_s"] or m["end"] < item["source_end_s"]):
            continue
        if "stem_sha256" in item and m["sha256"] != item["stem_sha256"]:
            raise ValueError("人声分轨签名已变更")
        found.append((path.with_suffix(".wav"), m["sha256"], _frame(m["start"])))
    if len(found) > 1:
        raise ValueError("同一选段对应多条人声分轨")
    return found[0] if found else (None, None, 0)


def _inventory(features):
    receipt = features.parent / "数据核验.json"
    if digest(receipt) != RECEIPT:
        raise ValueError("只接受 D 版 163 段的冻结数据核验记录")
    meta = _read(receipt)
    plan, audit = features / "plan.json", features / "audit.json"
    if digest(plan) != meta["plan_sha256"] or digest(audit) != meta["audit_sha256"]:
        raise ValueError("训练清单或时间轴与 D 版不符")
    hashes = meta["feature_sha256"]
    groups = defaultdict(list)
    names = set()
    for item, row in zip(_read(plan), _read(audit), strict=True):
        if (item["origin"] != "真人歌曲分轨" or item["split"] != "train" or
                row["split"] != "train" or row["sha256"] != item["sha256"]):
            raise ValueError("仅允许冻结的人声训练分轨")
        source, expected, origin = _source(item)
        if not source or not source.exists():
            source, expected = None, None
        elif (source, expected) not in groups:
            if source.resolve() != source or not source.is_relative_to(MATERIALS) or digest(source) != expected:
                raise ValueError("乐句上下文来源校验失败 " + source.name)
        offset = _frame(item.get("offset_s", 0)) - origin
        for f in row["fragments"]:
            name = f["clip"]
            if name in names or Path(name).name != name or name not in hashes:
                raise ValueError("重复或未知训练片段")
            start, end = offset + _frame(f["start"]), offset + _frame(f["end"])
            if start < 0 or start >= end:
                raise ValueError("原轨切点越界")
            names.add(name)
            groups[source, expected].append(_Cut(name, start, end, hashes[name]))
    if names != hashes.keys() or len(names) != 163:
        raise ValueError("训练片段数量不符")
    return groups


def _windows(cuts, radius):
    """Merge overlapping search windows within one verified track, never across tracks."""
    windows = []
    for cut in sorted(cuts, key=lambda x: x.start):
        a, b = max(0, cut.start - radius), cut.end + radius
        if windows and a <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], b)
        else:
            windows.append([a, b])
    return windows


def _aligned(wave, cut, reference):
    x = wave[cut.start * 400:cut.end * 400]
    if x.shape != reference.shape or len(x) != (cut.end - cut.start) * 400:
        raise ValueError("上下文未覆盖训练片段 " + cut.name)
    score = np.dot(x, reference) / max(float(np.linalg.norm(x) * np.linalg.norm(reference)), 1e-10)
    if not np.isfinite(score) or score < .99:
        raise ValueError("上下文与原片波形不对齐 " + cut.name)


def _checksum(key, f0):
    return sha256(key.encode() + f0.tobytes()).hexdigest()


def _save(path, key, f0):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as out:
        tmp = Path(out.name)
    try:
        with tmp.open("wb") as f:
            np.savez(f, f0=f0, checksum=_checksum(key, f0))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class PhraseContext:
    """Read complete clip cues before any outer batch or decoder window selection."""

    def __init__(self, features=FEATURES, *, radius=600, cache=False):
        if type(radius) is not int or radius < 0:
            raise ValueError("上下文半径必须是非负整数帧")
        self.features = Path(features).resolve()
        self.radius = radius
        self.cache = cache
        self.tracks = {}
        self.lookup = {}
        self.cues = {}
        self.extents = {}
        for (path, sha), cuts in _inventory(self.features).items():
            for cut in cuts:
                self.lookup[cut.name] = (path, sha, cut, cuts)
        self._model = None

    def _track(self, path, sha, cuts):
        if path in self.tracks:
            return self.tracks[path]
        windows = _windows(cuts, self.radius)
        key = sha256(json.dumps([1, sha, RECEIPT, ASSETS["rmvpe.pt"][1], windows,
                                [c.sha for c in cuts]]).encode()).hexdigest()
        dest = CACHE / (key + ".npz")
        if self.cache and dest.is_file():
            with np.load(dest, allow_pickle=False) as data:
                f0 = data["f0"]
                if (f0.dtype != np.float32 or f0.ndim != 1 or not np.isfinite(f0).all()
                        or str(data["checksum"]) != _checksum(key, f0)):
                    raise ValueError("乐句音高缓存校验失败")
        else:
            stereo = audio.decode(path, 0, None)
            # Reproduce prepare.py's time grid. Compare the actual waveform,
            # not just the nominal offset in a file name.
            mono = audio.resample(stereo.mean(1), audio.SR, 40000)
            filt = signal.butter(5, 48, "high", fs=40000, output="sos")
            wave = signal.sosfiltfilt(filt, mono).astype("f")
            for cut in cuts:
                p = self.features / "train" / cut.name
                if digest(p) != cut.sha:
                    raise ValueError("D 版训练特征已改变 " + cut.name)
                with np.load(p, allow_pickle=False) as d:
                    _aligned(wave, cut, d["audio"])
            f0 = np.zeros(len(stereo) // 441, dtype="f")
            if self._model is None:
                import torch
                from vendor.rvc.rmvpe import RMVPE
                with torch.random.fork_rng(devices=[]):
                    self._model = RMVPE(str(verified("rmvpe.pt")), False, device="cpu")
            for start, end in windows:
                end = min(end, len(f0))
                pitch = voice.analyze(stereo[start*441:end*441], "cpu", 0, pitch_model=self._model)[1]
                f0[start:end] = pitch[:end-start]
            if self.cache:
                _save(dest, key, f0)
        self.tracks[path] = f0
        return f0

    def get(self, path):
        from cover.phrase_plan import plan
        p = Path(path).resolve()
        if p.parent != self.features / "train" or p.name not in self.lookup:
            raise ValueError("不在 D 版训练清单中")
        if p.name not in self.cues:
            source, sha, cut, cuts = self.lookup[p.name]
            if digest(p) != cut.sha:
                raise ValueError("D 版训练特征已改变 " + p.name)
            with np.load(p, allow_pickle=False) as data:
                f0 = data["f0"]
            left = right = 0
            if source is not None and self.radius:
                track = self._track(source, sha, cuts)
                left = min(self.radius, cut.start)
                right = min(self.radius, len(track)-cut.end)
                if right < 0:
                    raise ValueError("原轨音高未覆盖切点")
                context = track[cut.start-left:cut.end+right].copy()
                # The supervised clip always keeps its own frozen F0.
                context[left:left+len(f0)] = f0
            else:
                context = f0
            _, cues = plan(context, vibrato=0.)
            values = cues[left:left+len(f0)].copy()
            if (len(f0) != cut.end-cut.start or values.shape != (len(f0), 4) or
                    values.dtype != np.float32 or not np.isfinite(values).all()):
                raise ValueError("乐句提示维度或数值异常")
            self.cues[p.name] = values
            self.extents[p.name] = (left, right)
            if len(self.cues) == len(self.lookup):
                self._model = None
        return self.cues[p.name]

    def summary(self):
        spans = list(self.extents.values())
        extended = sum(bool(a or b) for a, b in spans)
        return dict(clips=len(spans), extended=extended, local=len(spans)-extended,
                    left_frames=sum(a for a, _ in spans), right_frames=sum(b for _, b in spans),
                    tracks=len(self.tracks), radius=self.radius)
