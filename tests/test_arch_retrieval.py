"""Small synthetic, CPU-only tests for held-out-video retrieval."""
import numpy as np
import pytest

from training import arch_retrieval as r


def test_source_map_combines_parts_and_rejects_odd_hubert_offset():
    bv = "BV1abcdefXYZ"
    plan = [dict(bvid=bv, url=f"https://www.bilibili.com/video/{bv}/?p={i}", split="train", sha256=str(i))
            for i in range(2)]
    rows = [dict(split="train", sha256=str(i), clips=1,
                 fragments=[dict(clip=f"{i}.npz", start=2.01, end=4.08, flags=[])]) for i in range(2)]
    assert r.source_map(plan, rows) == {"0.npz":(bv,207), "1.npz":(bv,207)}
    rows[0]["fragments"][0]["start"] = .03
    with pytest.raises(ValueError, match="帧边界"):
        r.source_map(plan, rows)


def fixture():
    # Cross-source neighbors are deliberately much further away than all same-video rows.
    rng = np.random.default_rng(49)
    vectors = rng.normal(0, .03, size=(33,768)).astype("f")
    vectors[11:] += 1.
    owners = np.repeat(["u", "v", "w"], 11)
    clips = {f"{video}.npz":(video, slice(offset,offset+11), np.array([0.,220.,220.,0.]*5+[0.], dtype="f"))
             for video, offset in zip("uvw", (0,11,22))}
    return vectors, owners, clips


@pytest.mark.parametrize("odd", [True,False])
def test_exact_cross_video_knn_unvoiced_protection_and_repeat_alignment(odd):
    vectors, owners, clips = fixture()
    video, span, pitch = clips["u.npz"]
    if not odd:
        pitch = np.append(pitch, np.float32(220))
    bank = r.OtherVideos(vectors, owners, video)
    actual, ids = bank.mix(span, pitch)
    assert (owners[ids] != video).all()
    assert actual.shape == (len(pitch),768) and actual.dtype == np.float32
    dist = np.square(vectors[span,None] - vectors[None]).sum(axis=2)
    dist[:,owners == video] = np.inf
    expected = np.argsort(dist, axis=1)[:,:8]
    assert np.array_equal(ids, expected)
    weights = 1 / np.maximum(np.take_along_axis(dist, expected, axis=1), 1e-5)**2
    weights /= weights.sum(axis=1, keepdims=True)
    target = (vectors[expected] * weights[...,None]).sum(axis=1)
    coeff = np.where(pitch[::2] > 0, .52, .52*.28)
    mixed = vectors[span] + (target - vectors[span]) * coeff[:,None]
    np.testing.assert_allclose(actual, np.repeat(mixed, 2, axis=0)[:len(pitch)], atol=5e-7)
    actual[1,0] += 1
    with pytest.raises(ValueError, match="奇偶帧"):
        r.check_frames(actual,pitch,len(pitch))


def test_guard_partial_cache_audit_and_leakage(tmp_path, monkeypatch):
    vectors, owners, clips = fixture()
    monkeypatch.setattr(r, "corpus", lambda:(vectors, owners, clips))
    monkeypatch.setattr(r.torch, "set_num_threads", lambda _:None)
    monkeypatch.setattr(r.faiss, "omp_set_num_threads", lambda _:None)
    folder = tmp_path / "retrieval"
    original = r.build_group

    def interrupt(folder, vectors, owners, video, *args):
        if video == "v":
            raise RuntimeError("中断")
        return original(folder, vectors, owners, video, *args)

    monkeypatch.setattr(r,"build_group",interrupt)
    with pytest.raises(RuntimeError,match="中断"):
        r.build(tmp_path)
    assert (folder/"u.npz").exists() and not (folder/"manifest.json").exists()
    monkeypatch.setattr(r,"build_group",original)
    first = r.build(tmp_path)
    assert first["summary"]["neighbors_checked"] == 264
    assert first["summary"]["odd_clips"] == 3
    assert r.build(tmp_path) == r.build(tmp_path,verify=True) == first
    evidence = folder / "evidence/u.json"
    clean = evidence.read_bytes()
    poisoned = r.read(evidence)
    poisoned["neighbors"]["u.npz"][0][0] = 0
    r.atomic(evidence,poisoned)
    with pytest.raises(ValueError,match="同一 BV"):
        r.build(tmp_path)
    evidence.write_bytes(clean)
    (folder / "u.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError,match="缓存摘要"):
        r.build(tmp_path)
