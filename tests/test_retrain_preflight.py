"""Temporary synthetic inputs only. No model loading or real-corpus writes."""
import json

import numpy as np
import pytest

from assets import digest
from training import expand_high, retrain_preflight as audit


def cut(start=2., end=3.2):
    return dict(offset_s=start, source_end_s=end, regions=[[0, round(end-start, 2)]], file="clip.wav")


def test_touching_windows_are_distinct():
    first = [(0, 2)]
    row = audit.check_window(cut(), first, first + [(3.2, 5)])
    assert row["touches"] == 2
    assert row["same_source_base"] == row["same_source_candidates"] == 1
    assert row["overlap_s"] == 0 and row["below_2s"]
    assert audit.group({}, row, {"side_db": -18}) == audit.TAIL


@pytest.mark.parametrize("past", [[(1, 2.01)], [(3.19, 4)], [(0, 10)]])
def test_overlap_rejected(past):
    with pytest.raises(ValueError, match="重叠"):
        audit.check_window(cut(), [], past)


@pytest.mark.parametrize("bad", [cut(2, 3.19), cut(2, 6.31), cut(-1, 1), dict(cut(), regions=[[0, 2]])])
def test_cut_bounds(bad):
    with pytest.raises(ValueError, match="无效"):
        audit.check_window(bad, [], [])


def test_holdouts_and_duplicate_hashes(tmp_path, monkeypatch):
    path = tmp_path / "sample.wav"
    path.write_bytes(b"unit test")
    monkeypatch.setattr(expand_high, "MATERIALS", tmp_path)
    monkeypatch.setattr(expand_high, "_holdouts", lambda: ({"茜"}, {"BV0000000001"}, {"a"*64}))
    sources = expand_high._Sources()
    q = dict(cut(), file=path.name, bvid="BV0000000000", sha256=digest(path),
             url="/BV0000000000/", title="未见样本")
    for mod in (dict(title="《茜》"), dict(bvid="BV0000000001", url="/BV0000000001/"),
                dict(source_sha256="a"*64)):
        assert sources.check(dict(q, **mod)) == ["验证曲或对照曲"]
    assert not sources.check(q)
    assert sources.check(q) == ["片段哈希重复"]


def test_shifted_copy():
    x = np.random.default_rng(7).standard_normal(16000)
    x /= np.linalg.norm(x)
    peak, closest = expand_high._near_copy(np.pad(-x, (30, 70)), {"orig": x})
    assert peak > .95 and closest == "orig"


def test_total_does_not_stitch_runs():
    row = dict(seconds=3, voiced_s=2, c5=1, e5=.5, f5=.1, c5_run=.8, e5_run=.4, f5_run=.09)
    total = audit.totals([row, row])
    assert total["e5"] == 1 and total["e5_run"] == .4


def test_existing_reports_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "markdown", lambda x: x["note"])
    md = tmp_path / "候选预审-第二轮.md"
    md.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        audit.publish(tmp_path, dict(note="new"))
    assert md.read_bytes() == b"previous"
    assert not (tmp_path / "候选预审-第二轮.json").exists()
    audit.publish(tmp_path, dict(note="previous"))
    audit.publish(tmp_path, dict(note="previous"))
    with pytest.raises(FileExistsError):
        audit.publish(tmp_path, dict(note="changed"))


def test_manifest_drift_stops_before_analysis(tmp_path, monkeypatch):
    path = tmp_path / "试听清单.json"
    path.write_bytes(b"[]")
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "PINS", {path: digest(path)})
    path.write_bytes(b"[{}]")
    with pytest.raises(ValueError, match="快照"):
        audit.snapshot()


def test_unpinned_inputs_are_ignored(tmp_path, monkeypatch):
    folder = tmp_path / audit.PENDING
    folder.mkdir()
    wav = folder / "original.wav"
    wav.write_bytes(b"unit test")
    path = folder / "试听清单.json"
    path.write_text(json.dumps([{"file": wav.relative_to(tmp_path).as_posix()}]), encoding="utf8")
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "MATERIALS", tmp_path)
    monkeypatch.setattr(audit, "PINS", {path: digest(path)})
    (folder / "unreviewed.wav").write_bytes(b"not pinned")
    (tmp_path / "试听清单.json").write_bytes(b"not pinned")
    item, = audit.snapshot()
    assert item["batch"] == audit.PENDING
    assert audit.group(item, {}, {}) == audit.PENDING


def test_replaced_checker_never_runs(tmp_path, monkeypatch):
    path = tmp_path / "复核.py"
    path.write_bytes(b"once = 42")
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "HOME", tmp_path)
    monkeypatch.setattr(audit, "PINS", {path: digest(path)})
    assert audit.verifier() == 42
    path.write_bytes(b"raise AssertionError")
    with pytest.raises(ValueError, match="快照"):
        audit.verifier()


def test_second_batch_routing():
    second = dict(batch=audit.SECOND, bvid="BV1CN4y1u7Ub")
    assert audit.group(second, {}, {"side_db": -20}) == audit.FIRST
    other = dict(second, bvid="BV0000000000")
    assert audit.group(other, {}, {"side_db": -12.2}) == audit.CHECK
    assert audit.group(other, {}, {"side_db": -24}) == audit.OTHER
