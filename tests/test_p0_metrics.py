"""Signal-level checks for CPU diagnostics. No model or listening archive required."""
import csv
import json

import numpy as np
import pytest

from training import p0_metrics
from training.p0_metrics import SR, evaluate, save


def voice(level=.12, lag_ms=0, length=SR, steps=0):
    # Gaussian high-band transient on a stable pitched signal.
    t = np.arange(length)/SR
    return (.17*np.sin(2*np.pi*220*2**(steps/12)*t)
            + level*np.sin(2*np.pi*6500*t)*np.exp(-.5*((t-.5-.001*lag_ms)/.003)**2)).astype("float32")


def test_legacy_zero_hides_negative_error():
    r = evaluate(voice(), voice(.02), other=voice(), points=[50], pitch=0)
    a, b = r["events"][0]["A"], r["events"][0]["B"]
    assert a["legacy_db"] == b["legacy_db"] == 0
    assert r["paired"]["legacy_both_zero"] == 1
    assert r["paired"]["legacy_zero_separated_1db"] == r["paired"]["legacy_zero_level_n"] == 1
    assert a["signed_db"] < -6 and b["signed_db"] == 0
    assert a["weak_risk"] and not b["weak_risk"]
    assert r["summary"]["A"]["under_minus6db"] == 1
    assert r["paired"]["level_delta_db"]["A"] > 15
    assert r["paired"]["level_delta_db"]["B"] == 0
    json.dumps(r, allow_nan=False)


def test_excess_level_and_gain_invariance():
    x = voice(.3)
    r = evaluate(voice(), x, other=np.column_stack((x*.25, x*.75)), points=[50], pitch=0)
    a, b = r["events"][0]["A"], r["events"][0]["B"]
    for event in (a, b):
        assert event["strong_risk"]
        assert event["signed_db"] == event["legacy_db"] > 6
        assert event["level_delta_db"] == pytest.approx(20*np.log10(.3/.12), abs=.01)
    assert a["level_delta_db"] == pytest.approx(b["level_delta_db"], abs=.001)


def test_centroid_sign():
    r = evaluate(voice(), voice(lag_ms=15), other=voice(lag_ms=-15), points=[50], pitch=0)
    assert r["summary"]["A"]["timing_bias_ms"] == pytest.approx(15., abs=.01)
    assert r["summary"]["B"]["timing_bias_ms"] == pytest.approx(-15., abs=.01)
    assert r["paired"]["centroid_delta_ms"]["common_n"] == 1


def test_lost_anchor_and_missing_transient_are_distinct():
    r = evaluate(voice(), np.zeros(SR), other=voice(0), points=[50], pitch=0)
    a, b = r["summary"]["A"], r["summary"]["B"]
    assert a["anchor_lost_count"] == 1 and a["level_mae_db"] is None
    assert a["missed_frames"] == a["reference_frames"] > 0
    assert a["pitch_hit_pct"] == 0
    assert b["weak_risk_count"] == 1 and b["anchor_lost_count"] == 0
    assert b["timing_mae_ms"] is None
    assert r["paired"]["level_delta_db"] == dict(common_n=0, excluded=1, A=None, B=None)


def test_unmeasurable_guide_and_empty_windows_are_missing():
    r = evaluate(voice(0), voice(), pitch=0, points=[50])
    assert not r["events"][0]["eligible"]
    assert r["summary"]["A"]["level_n"] == 0
    assert r["summary"]["A"]["timing_n"] == 0
    assert evaluate(voice(), voice(), points=[])["summary"]["A"]["legacy_p90_db"] is None


def test_full_length_tail_and_segment_partition(tmp_path):
    n = SR*2+123
    r = evaluate(voice(length=n), voice(length=n, steps=5), other=voice(length=n),
                 points=[50, 100, 167], segment_s=1, include_frames=True)
    assert r["samples"] == n
    assert r["frames_10ms"] == 201
    assert r["segments"][-1]["end_s"] == n/SR
    assert r["frames"]["time_s"][[0, -1]].tolist() == [0., 2.]
    assert r["summary"]["A"]["pitch_hit_pct"] > 95
    assert r["summary"]["B"]["pitch_hit_pct"] == 0
    for name in ("count", "reference_frames", "level_n", "timing_n"):
        assert sum(x["summary"]["A"][name] for x in r["segments"]) == r["summary"]["A"][name]
    assert [x["summary"]["A"]["count"] for x in r["segments"]] == [1, 2, 0]
    save(r, tmp_path)
    report = json.loads((tmp_path/"逐项.json").read_text("utf8"))
    assert "frames" not in report and report["events"] == r["events"]
    with (tmp_path/"逐帧.csv").open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == 201


def test_locations_are_selected_from_guide_only():
    y = voice()
    y[:int(.43*SR)] = 0
    single = evaluate(y, voice(), pitch=0)
    paired = evaluate(y, np.zeros(SR), other=voice(), pitch=0)
    assert single["point_source"] == "guide" and single["events"]
    assert [e["frame"] for e in single["events"]] == [e["frame"] for e in paired["events"]]
    assert single["summary"]["A"] == paired["summary"]["B"]


def test_only_legacy_measurement_masks_pitch_edges():
    y = voice()
    new = evaluate(y, y, pitch=0, include_frames=True)
    old = evaluate(y, y, pitch=0, legacy_edges=True, include_frames=True)
    assert new["frames_10ms"] == old["frames_10ms"] == 100
    for section in (slice(10), slice(-10, None)):
        assert np.any(new["frames"]["A_code"][section] == 1)
        assert np.all(old["frames"]["A_code"][section] == 0)


def test_invalid_inputs():
    x = voice()
    for y in (x[:-1], np.full(SR, np.nan), np.zeros((SR, 3))):
        with pytest.raises(ValueError):
            evaluate(x, y)
    for kw in (dict(pitch=np.inf), dict(segment_s=0), dict(points=[50,50]), dict(points=[12])):
        with pytest.raises(ValueError):
            evaluate(x, x, **kw)
    with pytest.raises(ValueError):
        evaluate(np.zeros(SR), x)


def test_fixed_benchmark_checks_identity_and_full_length(tmp_path, monkeypatch):
    base = tmp_path/"制作04-整曲融合"
    shared = base/"共享输入"
    shared.mkdir(parents=True)
    src = tmp_path/"source"
    src.write_bytes(b"test-fixture")
    digest = p0_metrics._sha(src)
    n = SR+147
    monkeypatch.setattr(p0_metrics, "LOG", tmp_path)
    monkeypatch.setattr(p0_metrics, "SOURCE", src)
    monkeypatch.setattr(p0_metrics, "SOURCE_SHA", digest)
    monkeypatch.setattr(p0_metrics, "SOURCE_SAMPLES", n)
    guide = voice(length=n)
    np.save(shared/"guide.npy", np.column_stack((guide, guide)))
    np.save(shared/"dry.npy", voice(length=n, steps=5))
    files = {k:p0_metrics._sha(shared/(k+".npy")) for k in ("guide", "dry")}
    (shared/"参数.json").write_text(json.dumps(dict(steps=5, files=files)), "utf8")
    receipt = tmp_path/"架构06-咬字与声源"/"独立重训"/"权重验收.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(dict(ok=True, weights="model", index="bank")), "utf8")
    record = base/"H"/"fixture"/"处理记录.json"
    record.parent.mkdir(parents=True)
    row = dict(input_sha256=digest, full_song=True, offset_seconds=0, voice_preset="stage06",
               model_sha256="model", index_sha256="bank", index_rate=.52, auto_guide=True,
               lift=True, mix_mode="fusion", voice_semitones=5, backing_semitones=5,
               samples_per_channel=n)
    record.write_text(json.dumps(row), "utf8")
    assert p0_metrics.whole()["frames_10ms"] == 101
    monkeypatch.setattr(p0_metrics, "SOURCE_SAMPLES", n+1)
    with pytest.raises(ValueError, match="整曲"):
        p0_metrics.whole()
    monkeypatch.setattr(p0_metrics, "SOURCE_SAMPLES", n)
    np.save(shared/"dry.npy", guide)
    with pytest.raises(ValueError, match="音源"):
        p0_metrics.whole()
