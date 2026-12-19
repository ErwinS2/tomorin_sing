"""Synthetic P0 checks. No real archive, model, GPU, network, or training run is needed."""
from pathlib import Path

import numpy as np
import pytest

from training import p0_holdout as h


def ref():
    return dict(id="S217", title="「僕は…」", start=37.77, end=42.07, sha256="b"*64, source_sha256=h.SOURCE_SHA,
                path="训练素材/节选.wav", bvid=h.OFFICIAL, reviewed=True, status="补充备选", group="selected",
                split="reference_only", origin="MyGO_AveMujica 官方混音")


def plan(**kwargs):
    return dict(dict(title="另一首", sha256="c"*64, source_sha256="d"*64, bvid="BV0123456789",
                     file="素材.wav", origin="真人歌曲分轨", split="train"), **kwargs)


@pytest.mark.parametrize("old,new", [
    ("春日影 THE FIRST TAKE 版", "春日影 · 2025 现场"),
    ("潜在表明 - From THE FIRST TAKE", "潜在表明"),
    ("【MyGO】「迷路日々」Vocal only 纯人声", "迷路日々 · 6th LIVE"),
    ("猛独が襲う (Cover)", "猛独が襲う · 1st LIVE"),
    ("【高松燈/羊宮妃那】少女レイ(少女REI)「纯人声及伴奏」", "少女レイ · 燈翻唱"),
    ("「僕は…」", "「僕は…」/ MyGO!!!!! cover ver. (「我…」)"),
    ("「僕は…」", "Boku Wa"),
    ("林俊杰 - 浪漫血液", "浪漫血液 (Live)"),
])
def test_song_identity_ignores_recording_editions(old, new):
    assert h.song_key(old) == h.song_key(new)


@pytest.mark.parametrize("change", [
    dict(title="僕は… · 其他演唱"),
    dict(bvid=h.OFFICIAL, url=f"https://www.bilibili.com/video/{h.OFFICIAL}/?p=7"),
    dict(source_sha256=h.SOURCE_SHA), dict(sha256=h.SOURCE_SHA),
    dict(stem_sha256="b"*64), dict(input_sha256="b"*64),
])
def test_one_match_blocks_both_directions(change, monkeypatch):
    monkeypatch.setattr(h, "read", lambda _: [])
    assert not h.exclusions(ref(), {})
    row = plan(**change)
    for name in ("新训163", "历史计划", "架构05音高开发检查"):
        assert h.exclusions(ref(), {name: h.occupied([row])})[0].startswith(name)
    with pytest.raises(ValueError, match="留出冲突"):
        h.check_plan([row], [ref()])


@pytest.mark.parametrize("change", [dict(origin="AI翻唱"), dict(group="pending"), dict(reviewed=False),
                                    dict(origin="第三方转载"), dict(duplicate_of="T001"), dict(start=37.76),
                                    dict(source_sha256="a"*64), dict(status="隔离待核")])
def test_untrusted_source_or_unreviewed_interval_rejected(change):
    assert h.exclusions(dict(ref(), **change), {})


def test_comparison_song_is_reserved_even_when_bv_and_file_change(monkeypatch):
    monkeypatch.setattr(h, "read", lambda _: [])
    reserved = [dict(bvid="BV1kktuzXEX3", title="浪漫血液", sha256=h.SONG_SHA)]
    with pytest.raises(ValueError, match="同曲"):
        h.check_plan([plan(title="林俊杰 - 浪漫血液")], reserved)


def test_malformed_or_conflicting_identity_fails_closed():
    for row in [plan(url=f"https://www.bilibili.com/video/{h.OFFICIAL}"), plan(title="…"),
                plan(bvid=""), plan(sha256="wrong")]:
        with pytest.raises(ValueError):
            h.identifiers(row)


def test_partial_copy_with_delay_gain_dc_offset_and_reversed_polarity():
    rng = np.random.default_rng(291)
    a, b = rng.standard_normal((2, 3*h.SR))
    assert h.correlation(a, b) < .2
    b[129:129+h.SR] = -.31 * a[h.SR:2*h.SR] + .19
    assert h.correlation(a, b) > .99999
    with pytest.raises(ValueError):
        h.mono(np.zeros(h.SR), h.SR)


def test_plan_with_false_provenance_and_modified_wav_rejected(monkeypatch):
    x = np.random.default_rng(27).standard_normal(2*h.SR).astype("<f4")
    monkeypatch.setattr(h, "read", lambda _: [])
    monkeypatch.setattr(h, "inside", lambda root, value: Path(value))
    monkeypatch.setattr(h, "digest", lambda _: "c"*64)
    monkeypatch.setattr(h.sf, "read", lambda *a, **kw: (x[:, None], h.SR))
    monkeypatch.setattr(h.subprocess, "check_output", lambda *a: (-.5*x).tobytes())
    with pytest.raises(ValueError, match="疑似重合"):
        h.check_plan([plan()], [ref()])
    with pytest.raises(ValueError, match="非真人"):
        h.check_plan([plan(origin="AI翻唱")], [ref()])
    with pytest.raises(ValueError, match="源录音摘要"):
        h.check_plan([plan(source_sha256=None)], [ref()])


def test_manifest_tamper_and_replay_drift_both_rejected(monkeypatch):
    monkeypatch.setattr(h, "digest", lambda _: "0"*64)
    with pytest.raises(ValueError, match="冻结清单被修改"):
        h.verify()
    monkeypatch.setattr(h, "digest", lambda _: h.FROZEN)
    monkeypatch.setattr(h, "build", lambda: {"references": []})
    with pytest.raises(ValueError, match="现场复核"):
        h.verify()


def test_future_plan_and_features_do_not_expand_the_frozen_archive_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "ROOT", tmp_path)
    monkeypatch.setattr(h, "RECORDS", tmp_path / "训练记录")
    monkeypatch.setattr(h, "MEDIA", tmp_path)
    monkeypatch.setattr(h, "MANIFEST", tmp_path / "冻结清单.json")
    original = h.RECORDS / "新训163" / "特征"
    monkeypatch.setattr(h, "BASE", original.parent)
    future = h.RECORDS / "架构07" / "特征"
    clip = tmp_path / "素材.wav"
    clip.write_bytes(b"old training input")
    rows = [plan(sha256=h.digest(clip))]
    for folder in (original, future):
        (folder / "train").mkdir(parents=True)
        (folder / "plan.json").write_bytes(h.encode(rows))
        (folder / "train" / "data.npz").touch()
    old = original / "plan.json"
    h.MANIFEST.write_bytes(h.encode({"history": {"plans": {h.relative(old): h.digest(old)}}}))
    monkeypatch.setattr(h, "FROZEN", h.digest(h.MANIFEST))
    assert h.archive_plans() == [old]
    assert h.archive_files(h.archive_plans()) == [original / "train" / "data.npz"]
    h.check_plan(h.read(future / "plan.json"), [ref()])
    with pytest.raises(ValueError, match="同曲"):
        h.check_plan([dict(rows[0], title="僕は…")], [ref()])
