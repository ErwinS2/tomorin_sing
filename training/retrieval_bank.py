"""CPU-only metadata for the frozen pure20 FlatL2 index.

Run python -B -m training.retrieval_bank. Frame offsets are local to a clip
in 10 ms units. Both the original index and the inference query sample every
second frame, including the last frame of an odd-length clip.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from assets import ROOT

PURE = ROOT / "训练记录" / "纯净微调"
INDEX = PURE / "模型" / "voice.index"
BANK = ROOT / "训练记录" / "检索优化对照" / "bank.npz"
INDEX_SHA256 = "214d457225a930c93a7c680c8d5d1bfc2d491c5d361c8deeda5bd11de723b20c"
# Same ordered filenames and SHA-256s as the pure20 training run.
FEATURE_SHA256 = "27be6a91c062f38c0e49d4c70d6bb7a34587f3ea369439e0d9d139fb795f6e33"


def _aligned(vectors, paths):
    """Recover FAISS row IDs by replaying train.index_features without modifying it."""
    signature = hashlib.sha256()
    offsets, pitches, names = [], [], []
    start = 0
    for path in paths:
        signature.update(path.name.encode("utf8"))
        with path.open("rb") as stream:
            signature.update(hashlib.file_digest(stream, "sha256").digest())
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as clip:
                f0, phone = clip["f0"], clip["phone"]
        if (f0.ndim != 1 or not len(f0) or phone.shape != (len(f0), 768)
                or f0.dtype != np.float32 or phone.dtype != np.float32
                or not np.isfinite(f0).all() or f0.min() < 0 or f0.max() > 2000):
            raise ValueError(f"片段基频或特征异常 {path.name}")
        rows = phone[::2]
        stop = start + len(rows)
        if not np.array_equal(vectors[start:stop], rows):
            raise ValueError(f"索引行与原始特征不一致 {path.name}")
        names.append(path.name)
        offsets.append(np.arange(0, len(f0), 2, dtype=np.int32))
        pitches.append(f0[::2])
        start = stop
    if not start or start != len(vectors):
        raise ValueError("索引行数与片段总长度不一致")
    return dict(clip_names=np.asarray(names), frame=np.concatenate(offsets),
                clip=np.repeat(np.arange(len(names), dtype=np.int32), list(map(len, offsets))),
                f0=np.concatenate(pitches), feature_sha256=np.asarray(signature.hexdigest()))


def _other_scale(index, vectors, clip):
    """Median squared L2 to 8 nearest rows outside the query clip, using exact search."""
    longest = int(np.bincount(clip).max())
    if longest + 8 > len(clip):
        raise ValueError("其他片段不足 8 个检索帧")
    result = np.empty(len(clip), dtype=np.float32)
    for start in range(0, len(clip), 1024):
        pending = np.arange(start, min(start + 1024, len(clip)))
        # A wider second pass guarantees eight external neighbours even for
        # tightly clustered sustained notes. Never form a full NxN matrix.
        for k in (min(32, len(clip)), longest + 8):
            dist, ids = index.search(vectors[pending], k)
            if (ids < 0).any() or not np.isfinite(dist).all():
                raise ValueError("索引近邻不完整")
            dist[clip[ids] == clip[pending, None]] = np.inf
            nearest = np.partition(dist, 7, axis=1)[:, :8]
            ok = np.isfinite(nearest).all(axis=1)
            result[pending[ok]] = np.median(nearest[ok], axis=1)
            pending = pending[~ok]
            if not len(pending):
                break
        if len(pending):
            raise ValueError("跨片段检索标定失败")
    return np.maximum(result, np.float32(1e-5))


def _checksum(fields):
    h = hashlib.sha256()
    for key, value in sorted(fields.items()):
        h.update(str((key, value.dtype.str, value.shape)).encode())
        h.update(value.tobytes())
    return np.asarray(h.hexdigest())


def load_bank(path=BANK, *, index_sha256=INDEX_SHA256, size=None):
    """Validate all fields before using a bank with a specific index."""
    with np.load(path, allow_pickle=False) as z:
        fields = {key: z[key] for key in z.files}
    checksum = fields.pop("checksum", None)
    if (checksum is None or checksum.ndim or checksum != _checksum(fields)
            or set(fields) != {"clip", "frame", "clip_names", "scale", "f0",
                               "index_sha256", "feature_sha256"}):
        raise ValueError("检索元数据校验失败")
    if (fields["index_sha256"].shape != () or fields["index_sha256"] != INDEX_SHA256
            or index_sha256 != INDEX_SHA256 or fields["feature_sha256"].shape != ()
            or fields["feature_sha256"] != FEATURE_SHA256):
        raise ValueError("检索元数据与纯净索引或训练集不匹配")
    clip, frame, names = fields["clip"], fields["frame"], fields["clip_names"]
    f0, scale = fields["f0"], fields["scale"]
    if (f0.ndim != 1 or not f0.size or (size is not None and size != f0.size)
            or any(x.shape != f0.shape for x in (clip, frame, scale))
            or f0.dtype != np.float32 or scale.dtype != np.float32
            or not np.isfinite(f0).all() or f0.min() < 0 or f0.max() > 2000
            or not np.isfinite(scale).all() or scale.min() <= 0):
        raise ValueError("基频、距离尺度或索引长度无效")
    if (names.ndim != 1 or names.dtype.kind != "U" or len(set(names)) != len(names)
            or clip.dtype != np.int32 or frame.dtype != np.int32
            or clip[0] != 0 or clip[-1] != len(names) - 1 or frame[0] != 0
            or not np.isin(np.diff(clip), (0, 1)).all()
            or not np.array_equal(frame[1:], np.where(np.diff(clip), 0, frame[:-1] + 2))):
        raise ValueError("检索片段或帧序号无效")
    return fields


def build():
    import faiss

    raw = np.fromfile(INDEX, dtype=np.uint8)
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256:
        raise ValueError("纯净索引摘要不符")
    index = faiss.deserialize_index(raw)
    del raw
    if not isinstance(index, faiss.IndexFlatL2) or index.d != 768:
        raise ValueError("需要纯净微调的 768 维 FlatL2 索引")
    vectors = index.reconstruct_n(0, index.ntotal)
    fields = _aligned(vectors, sorted((PURE / "特征" / "train").glob("*.npz")))
    if fields["feature_sha256"] != FEATURE_SHA256:
        raise ValueError("纯净微调原始片段摘要不符")
    fields["index_sha256"] = np.asarray(INDEX_SHA256)
    threads = faiss.omp_get_max_threads()
    try:
        faiss.omp_set_num_threads(min(4, threads))
        fields["scale"] = _other_scale(index, vectors, fields["clip"])
    finally:
        faiss.omp_set_num_threads(threads)
    BANK.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=BANK.parent) as tmp:
        tmpfile = Path(tmp) / BANK.name
        np.savez_compressed(tmpfile, checksum=_checksum(fields), **fields)
        bank = load_bank(tmpfile, index_sha256=INDEX_SHA256, size=index.ntotal)
        tmpfile.replace(BANK)
    return bank


if __name__ == "__main__":
    bank = build()
    print(BANK, len(bank["clip_names"]), "段", len(bank["f0"]), "行")
    print("跨片段距离尺度 5/50/95 分位", np.percentile(bank["scale"], [5, 50, 95]))
