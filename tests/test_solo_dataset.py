"""Synthetic, temporary corpora. Never open or write the actual training datasets."""
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from assets import digest
from train import require_features
from training import expand_high
from training import solo_dataset as solo


def _save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


def _ready(path, plan, audit):
    _save(path / "plan.json", plan)
    _save(path / "audit.json", audit)
    (path / "READY").write_text(digest(path / "audit.json"), "ascii")


def _source(path, bv, offset, seed):
    rng = np.random.default_rng(seed)
    sr = solo.audio.SR
    x = rng.normal(0, .02, sr * 2).astype("f")
    sf.write(path, x, sr, subtype="PCM_24")
    return dict(origin="真人歌曲分轨", file=path.relative_to(solo.MATERIALS).as_posix(),
                title="新录音" if offset else "旧录音", bvid=bv, offset_s=offset,
                regions=[[0., 2.]], metadata={"review": "已听评"}, split="train",
                url=f"https://www.bilibili.com/video/{bv}/?p=1", sha256=digest(path))


def _feature(directory, q, i):
    name = f"{i:02d}_000000_000200.npz"
    wav = solo.audio.decode(solo.MATERIALS / q["file"], 0, None)
    mono = solo.audio.resample(wav.mean(1), solo.audio.SR, 40000)
    filt = signal.butter(5, 48, "high", fs=40000, output="sos")
    y = signal.sosfiltfilt(filt, mono).astype("f")
    y *= .9 * .95 / np.max(np.abs(y)).item() + .05
    np.savez(directory / "train" / name, audio=y, phone=np.ones((200, 768), "f"),
             f0=np.full(200, 222., dtype="f"))
    frag = dict(start=0., end=2., clip=name, flags=[], voiced_s=2., c5_s=0., g4_s=0.)
    return dict(name=Path(q["file"]).name, sha256=q["sha256"], split="train", seconds=2.,
                clips=1, candidates=1, voiced_s=2., c5_s=0., g4_s=0., fragments=[frag])


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    material, records = tmp_path / "训练素材", tmp_path / "训练记录"
    catalog = material / "真人新候选"
    paths = dict(ROOT=tmp_path, MATERIALS=material, RECORDS=records, CANDIDATES=catalog,
                 WAVS=catalog / "入选", BASE=records / "纯净微调" / "特征",
                 STAGE=records / "独唱筛选" / "提取", INPUT=material / "独唱增补片段.json",
                 OUTPUT=records / "独唱增补", MANIFEST=material / "独唱增补.json")
    for key, value in paths.items():
        monkeypatch.setattr(solo, key, value)
    monkeypatch.setattr(expand_high, "MATERIALS", material)
    monkeypatch.setattr(expand_high, "_holdouts", lambda: ({"茜", "旧对照"}, {"BV0000000000"}, set()))
    tests = tmp_path / "输入" / "慢情歌对照"
    tests.mkdir(parents=True)
    holdout = tests / "曲.m4a"
    holdout.write_bytes(b"test")
    _save(tests / "曲目.json", [dict(title="保留对照", file=holdout.name, sha256=digest(holdout),
                                 url="https://www.bilibili.com/video/BV9999999999/")])
    for directory in (solo.BASE, solo.STAGE):
        (directory / "train").mkdir(parents=True)
        (directory / "holdout").mkdir()
    solo.WAVS.mkdir(parents=True)
    bvid = "BV1234567890"
    raw = catalog / (bvid + ".m4a")
    raw.write_bytes(b"official raw")
    _save(raw.with_suffix(".json"), dict(title="新录音 covered by 燈", sha256=digest(raw),
          url=f"https://www.bilibili.com/video/{bvid}/?p=1", stream={"duration": 20}))
    old = _source(material / "a.wav", "BVabcdefghij", 0, 1)
    oldrow = _feature(solo.BASE, old, 0)
    _ready(solo.BASE, [old], [oldrow])
    baseline = next((solo.BASE / "train").glob("*.npz"))
    _save(solo.BASE.parent / "逐段复核.json", dict(feature_sha256={baseline.name: digest(baseline)}))
    monkeypatch.setattr(solo, "BASE_COUNT", 1)
    monkeypatch.setattr(solo, "BASE_ANCHORS",
                        {name: digest(solo.BASE.parent / name) for name in solo.BASE_ANCHORS})
    plan = [_source(solo.WAVS / f"{i}.wav", bvid, 1 + 2 * i, i + 2) for i in range(2)]
    report = [_feature(solo.STAGE, q, i) for i, q in enumerate(plan)]
    _save(solo.INPUT, plan)
    _ready(solo.STAGE, plan, report)
    return plan, report, baseline


def test_non_overlapping_windows_merged_and_verified(corpus):
    _, _, baseline = corpus
    original = digest(baseline)
    checked = solo.build(check=True)
    assert checked["added"]["clips"] == 2
    assert not solo.OUTPUT.exists() and not solo.MANIFEST.exists()
    result = solo.build()
    assert result["merged"]["clips"] == 3 and result["merged"]["seconds"] == 6
    target = solo.OUTPUT / "特征"
    require_features(target)
    assert digest(baseline) == original == digest(target / "train" / baseline.name)
    assert solo.build(verify=True) == result
    plan = solo.read(solo.MANIFEST)
    assert plan[1]["source_sha256"] == plan[2]["source_sha256"]
    assert [q["source_end_s"] for q in plan[1:]] == [3., 5.]
    assert {p.name for p in (target / "train").iterdir()} == {
        baseline.name, "solo_00_000000_000200.npz", "solo_01_000000_000200.npz"}
    with pytest.raises(FileExistsError):
        solo.build()


def test_copy_fallback_and_exclusive_rollback(corpus, monkeypatch):
    _, _, baseline = corpus
    sha = digest(baseline)

    def unsupported(*args):
        raise PermissionError("no links")

    monkeypatch.setattr(os, "link", unsupported)
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError("copy failed")

        patch.setattr(shutil, "copyfileobj", fail)
        with pytest.raises(OSError, match="copy failed"):
            solo.build()
    assert not solo.OUTPUT.exists() and not solo.MANIFEST.exists()
    assert digest(baseline) == sha
    assert solo.build()["hard_links"] == 0
    (solo.OUTPUT / "特征" / "train" / baseline.name).write_bytes(b"tamper")
    with pytest.raises(ValueError, match="校验失败"):
        solo.build(verify=True)
    assert digest(baseline) == sha


@pytest.mark.parametrize("case", ("overlap", "test", "oldtest", "rawhash", "page", "leak",
                                  "ai", "row", "flags", "missing", "trim", "plan", "wav", "dup"))
def test_rejections_do_not_publish_partial_corpora(corpus, case):
    plan, rows, _ = corpus
    q = plan[1]
    if case == "overlap":
        q["offset_s"] = 2.99
    if case == "test":
        q["title"] = "保留对照"
    if case == "oldtest":
        q["title"] = "旧对照"
    if case == "rawhash":
        q["source_sha256"] = "0" * 64
    if case == "page":
        q["url"] = q["url"][:-1] + "2"
    if case == "leak":
        q["file"] = "../a.wav"
    if case == "ai":
        q["origin"] = "AI翻唱"
    if case == "row":
        rows[0]["clips"] = 0
    if case == "flags":
        rows[1]["fragments"][0]["flags"] = ["复核未通过"]
    if case == "missing":
        (solo.STAGE / "train" / rows[1]["fragments"][0]["clip"]).unlink()
    if case == "trim":
        q["regions"] = [[0., 1.8]]
    if case == "wav":
        files = sorted((solo.STAGE / "train").glob("*.npz"))
        shutil.copyfile(files[0], files[1])
    if case == "dup":
        shutil.copyfile(solo.MATERIALS / plan[0]["file"], solo.MATERIALS / q["file"])
        q["sha256"] = rows[1]["sha256"] = plan[0]["sha256"]
    _save(solo.INPUT, plan)
    if case == "plan":
        q["title"] = "旧计划与提取版本不符"
    _ready(solo.STAGE, plan, rows)
    with pytest.raises(ValueError):
        solo.build()
    assert not solo.OUTPUT.exists() and not solo.MANIFEST.exists()


def test_base_hash_and_existing_manifest_protected(corpus):
    _, _, baseline = corpus
    solo.MANIFEST.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        solo.build()
    assert solo.MANIFEST.read_bytes() == b"keep"
    with baseline.open("ab") as f:
        f.write(b"edited")
    with pytest.raises(ValueError, match="基线 NPZ"):
        solo.build(check=True)
