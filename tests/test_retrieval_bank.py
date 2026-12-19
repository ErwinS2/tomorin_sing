import hashlib

import faiss
import numpy as np
import pytest

from training import retrieval_bank as bank


def sample(tmp_path):
    rng = np.random.default_rng(9)
    rows = []
    for name, n in (("b", 18), ("a", 77)):
        x = rng.normal(size=((n + 1) // 2, 768)).astype("f")
        if name == "b":
            x += 5  # all top 32 for an 'a' query belong to 'a'
        np.savez(tmp_path / (name + ".npz"), phone=x.repeat(2, axis=0)[:n],
                 f0=np.arange(n, dtype=np.float32))
        rows.insert(0, x)
    return np.concatenate(rows), sorted(tmp_path.glob("*.npz"))


def test_exact_replay_uses_even_offsets_in_each_clip(tmp_path):
    rows, paths = sample(tmp_path)
    fields = bank._aligned(rows, paths)
    assert fields["clip_names"].tolist() == ["a.npz", "b.npz"]
    np.testing.assert_array_equal(fields["frame"], np.r_[0:77:2, 0:18:2])
    np.testing.assert_array_equal(fields["clip"], np.repeat([0, 1], [39, 9]))
    np.testing.assert_array_equal(fields["f0"], fields["frame"])
    with pytest.raises(ValueError, match="行与原始特征"):
        bank._aligned(rows[::-1], paths)
    with pytest.raises(ValueError, match="总长度"):
        bank._aligned(rows, paths[:1])


def test_scale_matches_exact_external_neighbours_after_widening(tmp_path):
    x, paths = sample(tmp_path)
    clip = bank._aligned(x, paths)["clip"]
    idx = faiss.IndexFlatL2(768)
    idx.add(x)
    scale = bank._other_scale(idx, x, clip)
    dist = ((x[:, None] - x[None, :]) ** 2).sum(axis=-1)
    dist[clip[None] == clip[:, None]] = np.inf
    np.testing.assert_allclose(scale, np.median(np.sort(dist)[:, :8], axis=1), rtol=5e-6)
    with pytest.raises(ValueError, match="不足 8"):
        bank._other_scale(idx, x, np.zeros_like(clip))


def test_build_verify_and_refuse_wrong_index_or_changed_input(tmp_path, monkeypatch):
    train = tmp_path / "特征" / "train"
    train.mkdir(parents=True)
    x, paths = sample(train)
    idx = faiss.IndexFlatL2(768)
    idx.add(x)
    raw = faiss.serialize_index(idx)
    i, out = tmp_path / "voice.index", tmp_path / "输出" / "bank.npz"
    raw.tofile(i)
    sha = hashlib.sha256(raw).hexdigest()
    for key, value in dict(PURE=tmp_path, INDEX=i, BANK=out, INDEX_SHA256=sha,
                           FEATURE_SHA256=bank._aligned(x, paths)["feature_sha256"].item()).items():
        monkeypatch.setattr(bank, key, value)
    built = bank.build()
    np.testing.assert_array_equal(built["f0"], np.r_[0:77:2, 0:18:2])
    assert bank.load_bank(out, index_sha256=sha, size=48)["index_sha256"].item() == sha
    with pytest.raises(ValueError, match="不匹配"):
        bank.load_bank(out, index_sha256="wrong")
    with pytest.raises(ValueError, match="长度"):
        bank.load_bank(out, index_sha256=sha, size=49)
    # Mutating only F0 would evade feature-vector comparison, but not the signature.
    np.savez(paths[1], phone=x[39:].repeat(2, axis=0), f0=np.ones(18, dtype="f"))
    before = out.read_bytes()
    with pytest.raises(ValueError, match="片段摘要"):
        bank.build()
    assert out.read_bytes() == before
    assert i.read_bytes() == raw.tobytes()
    i.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="索引摘要"):
        bank.build()
    np.savez(out, **built, checksum=np.asarray("corrupted"))
    with pytest.raises(ValueError, match="校验失败"):
        bank.load_bank(out, index_sha256=sha)
    built["frame"][0] = 2
    np.savez(out, **built, checksum=bank._checksum(built))
    with pytest.raises(ValueError, match="帧序号"):
        bank.load_bank(out, index_sha256=sha)
