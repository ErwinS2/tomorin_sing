"""Exercise the local report with synthetic metric rows only."""
import json

import pytest

from training import report163 as rep
from training.verify_ballads import summarize


@pytest.fixture
def rows():
    playlist = []
    for i in range(43):
        item = dict(title=("安静", "搁浅", "可惜没如果", "茜")[i-39] if i >= 39 else f"歌曲{i}",
                    collection="开发" if i >= 39 else "华语对照", source=f"src-{i}",
                    pitch=5, duration=16, models={}, checks=dict(spread_lu=i*1e-5, peak_dbtp=-3+i*.04),
                    inference=dict(full=dict(filled_frames=2 if i % 2 else 0, protected_frames=50)),
                    praat={})
        for k, version in enumerate(rep.KEYS):
            item["models"][version] = dict(label=f"标签{k}", model=f"weight{min(k,2)}",
                                           index="old" if k == 0 else "new")
            metrics = item["praat"][version] = {}
            for scope, seconds in (("all", 10 if i % 2 else 3), ("upper_decile", 1),
                                   ("target_c5", (0, .49, .5, .75)[i % 4])):
                metrics[scope] = dict(source_threshold_hz=440*2**(-2/12) if scope == "target_c5" else 300,
                                      source_seconds=seconds, detected_pct=92+k if seconds else None,
                                      longest_undetected_ms=100-k*10 if seconds else 0,
                                      within_50_cents_pct=(50 if i >= 39 else 80 + k * (i % 3)) if seconds else None)
        playlist.append(item)
    return playlist


def test_summary_scores_and_matched_intervals(rows, tmp_path):
    work = tmp_path / "synthetic"
    rep.write_report(rows, work)
    output = work / "统计.json"
    raw = output.read_bytes()
    doc = json.loads(raw)
    report = (work / "验收.md").read_text("utf8")
    assert doc["tracks"] == 172
    assert doc["max_spread_lu"] == pytest.approx(.00042)
    assert doc["max_peak_dbtp"] == pytest.approx(-1.32)
    assert all(m["label"] in report for m in rows[0]["models"].values())
    assert "区间" in report and "开发曲" in report and "盲听" in report
    groups = doc["groups"]
    assert groups["development"]["n"] == 4
    assert "可惜没如果" in groups["development"]["titles"] and "可惜没如果" in report
    assert groups["development"]["all"]["means"]["within_50_cents_pct"]["solo"] == 50
    assert groups["all"]["inference"]["protected_frames"] == dict(songs=43, frames=2150, seconds=21.5)
    ev = groups["evaluation"]
    assert ev["n"] == 39
    assert "可惜没如果" not in ev["titles"] and "39 首对照曲" in report
    assert ev["inference"]["filled_frames"] == dict(songs=19, frames=38, seconds=.38)
    assert ev["target_c5"]["n"] == 19
    assert ev["target_c5"]["seconds"] == 11.75
    assert ev["all"]["means"]["within_50_cents_pct"]["solo"] == 80
    assert ev["all"]["means"]["missed_pct"]["full"] == 5
    assert ev["all"]["pairs"]["full-fresh"]["missed_pct"]["ci"] == [-1, -1]
    assert ev["all"]["pairs"]["fresh-tune"]["longest_undetected_ms"]["mean"] == -10
    ref = summarize(rows[:39], keys=rep.KEYS, pairs=rep.PAIRS)
    for scope in rep.SCOPES:
        assert ev[scope]["means"]["within_50_cents_pct"] == ref[scope]["means"]
        for _, a, b in rep.PAIRS:
            hit = ev[scope]["pairs"][a+"-"+b]["within_50_cents_pct"]
            expected = ref[scope]["pairs"][a, b]
            assert hit["ci"] == pytest.approx(expected["ci"])
            assert hit["mean"] == pytest.approx(expected["mean"])
            assert (hit["higher"], hit["tied"], hit["lower"]) == expected["counts"]
    rep.write_report(rows, work)
    assert output.read_bytes() == raw


def test_zero_and_single_song_scope_do_not_invent_intervals(rows, tmp_path):
    for i, row in enumerate(rows):
        for arm in row["praat"].values():
            arm["target_c5"].update(source_seconds=.5 if i == 2 else .49,
                                    within_50_cents_pct=90, detected_pct=97)
    rep.write_report(rows, tmp_path)
    groups = json.loads((tmp_path / "统计.json").read_text("utf8"))["groups"]
    assert groups["development"]["target_c5"]["n"] == 0
    assert groups["evaluation"]["target_c5"]["n"] == 1
    assert groups["evaluation"]["target_c5"]["pairs"]["fresh-tune"]["within_50_cents_pct"]["ci"] is None


@pytest.mark.parametrize("change", [
    lambda x: x.pop(),
    lambda x: x[0].update(pitch=12),
    lambda x: x[1].update(source=x[0]["source"]),
    lambda x: x[0]["checks"].update(peak_dbtp=-.8),
    lambda x: x[0]["checks"].update(spread_lu=.025),
    lambda x: x[0]["models"]["full"].update(model="other"),
    lambda x: x[0]["models"]["tune"].update(index="other"),
    lambda x: x[0]["inference"]["full"].update(protected_frames=-1),
    lambda x: x[1]["praat"]["tune"]["all"].update(source_seconds=4),
    lambda x: x[1]["praat"]["solo"]["all"].update(detected_pct=10),
])
def test_invalid_does_not_publish(rows, change, tmp_path):
    change(rows)
    with pytest.raises(ValueError):
        rep.write_report(rows, tmp_path)
    assert not any(tmp_path.iterdir())
