"""CPU tests of the cache-only octave experiment."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from training import post_octave as p


def plan(n):
    return dict(voice_semitones=12, rvc_semitones=n, vocal_post_semitones=12 - n, backing_semitones=0)


def example(c5=1., score=80, gap=30):
    metrics = {s: dict(source_threshold_hz=(440 * 2 ** (-9 / 12) if s == "target_c5" else 100),
                       source_seconds=c5 if s == "target_c5" else 1.,
                       detected_pct=99, within_50_cents_pct=score, longest_undetected_ms=gap)
               for s in p.SCOPES}
    return dict(title="测试", pitch=12, praat={k: deepcopy(metrics) for k in p.ARMS},
                plans=dict(direct=plan(12), split=plan(6), fixed=plan(9), post=plan(0)))


def reference(row):
    return {field: {old: row[field][key] for key, old in p.OLD.items()} for field in ("plans", "praat")}


def test_disallow_duplicate_or_wrong_pitches():
    row = example()
    p.check_plans(row["plans"], reference(row))
    row["plans"]["post"] = plan(9)
    with pytest.raises(ValueError, match="分担比例"):
        p.check_plans(row["plans"], reference(row))
    row["plans"]["post"] = plan(0)
    row["plans"]["split"] = plan(9)
    with pytest.raises(ValueError, match="split 与 fixed"):
        p.check_plans(row["plans"], reference(row))
    row["plans"]["fixed"]["backing_semitones"] = 1
    with pytest.raises(ValueError, match="伴奏"):
        p.check_plans(row["plans"], reference(row))


def test_summary_weights_songs_and_groups_high_notes():
    result, report = p.summary([example(.45, 90, 50), example(1., 60, 80)])
    assert result["all"]["means"]["post"] == 75
    assert result["target_c5"]["means"]["direct"] == 60
    assert result["target_c5"]["songs"] == 1
    assert result["upper_decile"]["arms"]["post"]["max_longest_ms"] == 80
    assert result["all"]["arms"]["split"]["mean_longest_ms"] == 65
    assert "原调生成后升 12" in report
    mismatch = example()
    mismatch["praat"]["post"]["all"]["source_seconds"] = .5
    with pytest.raises(ValueError, match="源时长"):
        p.summary([mismatch])


def test_backing_must_stay_sample_aligned():
    x = np.random.default_rng(22).standard_normal((10000, 2))
    assert p.alignment(x * .6, x)["lag_samples"] == 0
    with pytest.raises(ValueError, match="延迟"):
        p.alignment(np.roll(x, 1, axis=0), x)


def test_high_band_ratio_rejects_backing_and_tracks_vocal():
    t = np.arange(2 * p.mandarin.SR) / p.mandarin.SR
    backing = np.random.default_rng(25).normal(0, .15, (len(t), 2))
    mid = .1 * np.sin(2 * np.pi * 500 * t)
    top = .1 * np.sin(2 * np.pi * 7000 * t)
    observed = p.spectrum(.37 * backing + (mid + .5 * top)[:, None], backing)
    assert observed[0] == pytest.approx(20 * np.log10(.5), abs=.01)
    assert observed[1] == pytest.approx(p.audio.loudness(mid + .5 * top), abs=.01)
    with pytest.raises(ValueError, match="单声道伴奏"):
        p.spectrum(backing, np.zeros_like(backing))


def test_cached_song_replay_fair_render_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "WORK", tmp_path)
    monkeypatch.setattr(p, "OUT", tmp_path / "out")
    monkeypatch.setattr(p.octave20, "OUT", tmp_path / "old")
    calls, yields, guards = [], [], []
    monkeypatch.setattr(p.mandarin, "yield_to_studio", lambda: yields.append(1))
    monkeypatch.setattr(p.thermal, "pause_if_hot", lambda block: guards.append(block))
    ref = reference(example())
    ident = dict(model=p.EXPECTED[0], index=p.EXPECTED[1], label="微调 20+2")
    ref.update(title="曲", artist="歌手", start=10, source="abc", duration=16, pitch=12,
               rate=p.mandarin.RATE, room=.08, hashes={}, models={k: ident for k in p.OLD.values()})
    original = p.octave20.OUT / "歌手 - 曲"
    original.mkdir(parents=True)
    backing = np.random.default_rng(7).normal(0, .01, (24 * p.mandarin.SR, 2)).astype("f")
    guide = np.zeros_like(backing)
    t = np.arange(16 * p.mandarin.SR) / p.mandarin.SR

    def mix(n):
        return backing[p.mandarin.CORE] + (.02 * np.sin(2 * np.pi * (300 + n) * t)).astype("f")[:, None]

    old = [mix(12), mix(6)]
    p.mandarin.match_loudness(old)
    for key, wav in zip(p.OLD.values(), old, strict=True):
        path = original / (key + ".wav")
        p.audio.save(path, wav, final=True)
        ref["hashes"][key] = p.digest(path)
    p.atomic(original / "对照.json", ref)

    def convert(vocal, music, step, keys):
        assert keys == ("pure20",)
        assert np.array_equal(vocal, guide) and np.array_equal(music, backing)
        calls.append(step)
        n = {12: 12, "octave": 6, "octave9": 9, "post12": 0}[step]
        return [mix(n)], {"pure20": example()["praat"]["direct"]}, dict(pitch_plan=plan(n), eq=True)

    session = SimpleNamespace(convert=convert, identities={"pure20": ident})
    args = session, "歌手", "曲", 10, "abc", guide, backing
    row = p.song(*args)
    assert calls == [12, "octave", "octave9", "post12"]
    assert guards == [True] * 4 and len(yields) == 4
    assert row["checks"]["spread_lu"] < .025
    assert row["checks"]["replay"]["direct"]["relative_error"] < .001
    assert row["checks"]["alignment"]["post"]["lag_samples"] == 0
    assert p.song(*args) == row
    assert len(calls) == 4
    assert len(list(p.OUT.rglob("*.wav"))) == 4

    monkeypatch.setattr(p, "TITLES", ("曲",))
    monkeypatch.setattr(p.octave20, "inputs", lambda: [args[1:]])
    p.atomic(p.WORK / "实测.json", [row])
    p.atomic(p.WORK / "汇总.json", p.summary([row])[0])
    before = {f: f.stat().st_mtime_ns for f in tmp_path.rglob("*") if f.is_file()}
    p.audit()
    assert {f: f.stat().st_mtime_ns for f in tmp_path.rglob("*") if f.is_file()} == before
    p.atomic(p.WORK / "汇总.json", {})
    with pytest.raises(ValueError, match="汇总"):
        p.audit()
    assert len(calls) == 4
