"""Synthetic fixtures only. No archived take, real model or GPU is needed."""
import json

import numpy as np
import pytest

from training import stage06_evaluate as ev


def test_dry_track_requires_digest_matched_mono_and_level(monkeypatch, tmp_path):
    check = dict(sha256="original", lufs=-16., dbtp=-1.1)
    row = dict(checks={"files": {"E_dry": check}}, gain_db={"E_dry": -2.4})
    y = np.zeros((100, 2), "f")
    monkeypatch.setattr(ev, "digest", lambda path: "original")
    monkeypatch.setattr(ev, "load_wav", lambda *args: y)
    monkeypatch.setattr(ev.audio, "loudness", lambda x: -16.)
    _, info = ev.dry(tmp_path, 0, "E", row)
    assert info["gain_db"] == -2.4
    y[1, 1] = .01
    with pytest.raises(ValueError, match="干声"):
        ev.dry(tmp_path, 0, "E", row)
    y[1, 1] = 0.
    check["lufs"] = -13.
    with pytest.raises(ValueError, match="响度"):
        ev.dry(tmp_path, 0, "E", row)
    check["sha256"] = "changed"
    with pytest.raises(ValueError, match="摘要"):
        ev.dry(tmp_path, 0, "E", row)


def test_relative_words_resist_matching_gain_and_detect_independent_fricative():
    # Locally voiced vowels and well-separated consonant bursts.
    sr = ev.SR
    t = np.arange(16*sr)/sr
    d = np.sin(2*np.pi*250*t)*.12
    for a, b in ev.ab.STARTS:
        section = slice(a*441, b*441)
        d[section] += .05*np.sin(2*np.pi*8000*t[section])
    e = d*.5
    a, b = ev.ab.STARTS[1]
    section = slice(a*441, b*441)
    e[section] += .025*np.sin(2*np.pi*8000*t[section])
    results = ev.compare_words({"D": d, "E": e}, {"D": 0., "E": 20*np.log10(.5)}, ev.ab.measure(d))
    assert [s["word"] for s in results] == ["开", "记", "很"]
    assert [s["results"]["E"]["vowel_vs_D_db"] for s in results] == pytest.approx([0.]*3, abs=1e-8)
    assert [s["results"]["E"]["excess_db"] for s in results] == pytest.approx([0., 6.02, 0.], abs=.01)
    assert abs(results[0]["results"]["E"]["centroid_delta_ms"]) < .001


def test_english_preserves_signed_deltas_and_original_centers(monkeypatch):
    spikes = np.zeros(1600)
    spikes[[316, 1361]] = [7., 3.]
    spikes[315] = 15.  # Outside the same 120 ms window.
    monkeypatch.setattr(ev.old, "spikes", lambda x: x)
    a, b = ev.english({"E": spikes}, [.3, 3.20, 13.60], [1., 2., 4.])
    assert a["results"]["E"] == dict(peak_s=3.16, peak_db=7., signed_db=5., excess_db=5.)
    assert b["results"]["E"]["signed_db"] == -1.
    assert b["results"]["E"]["excess_db"] == 0.


def test_common_pitch_support_harmonic_change_unvoiced_and_gain_invariance(monkeypatch):
    sr = ev.SR
    n = 200
    t = np.arange(sr*2)/sr
    guide = (.12*np.sin(2*np.pi*150*t)).astype("f")
    d = (.12*np.sin(2*np.pi*200*t) + .03*np.sin(2*np.pi*400*t)).astype("f")
    e = (.12*np.sin(2*np.pi*200*t) + .06*np.sin(2*np.pi*400*t)).astype("f")
    gap = slice(80*441, 110*441)
    breath = np.random.default_rng(4).normal(0., .008, gap.stop-gap.start)
    for x in (guide, d, e):
        x[gap] = breath
    b = d*.4
    ref = np.full(n, 150.)
    ref[80:110] = 0.
    out = ref*(200/150)
    dropped = out.copy()
    dropped[35:50] = 0.
    pitch = {id(guide): ref, id(d): out, id(b): out, id(e): dropped}
    monkeypatch.setattr(ev.silk, "_pitch", lambda x: pitch[id(x)])
    rows, samples, support = ev.pitch_and_tone(guide, {"D": d, "B": b, "E": e}, 5)
    assert rows["D"]["within_50_cents_pct"] == 100.
    assert rows["E"]["within_50_cents_pct"] == 90.
    assert rows["E"]["undetected_s"] == .15
    assert support["common_s"] < support["stable_s"]
    metrics = ev.paired(samples)
    assert metrics["high_h2_4_vs_h1_db"]["results"]["E"]["median_db"] is None
    assert metrics["low_h2_4_vs_h1_db"]["results"]["E"]["vs_D_db"] == pytest.approx(6.02, abs=.1)
    assert metrics["low_h2_4_vs_h1_db"]["results"]["B"]["vs_D_db"] == pytest.approx(0., abs=.01)
    assert metrics["soft_unvoiced_level_db"]["seconds"] > .1
    assert metrics["soft_unvoiced_level_db"]["results"]["B"]["vs_D_db"] == pytest.approx(0., abs=.01)
    assert metrics["quiet_voiced_gap_db"]["seconds"] >= .1
    json.dumps(metrics, allow_nan=False)


def test_archive_timing_and_previous_results_cannot_drift():
    scores = dict(excess_db=[1., 2.], contour_error_db=[1., 2.], within_50_cents_pct=90.)
    row = dict(title="synthetic", offsets=[.1, .2], results={k: scores for k in "ABCD"})
    orig = json.loads(json.dumps(row))
    ev.verify_archive(row, orig)
    row["offsets"][0] += .01
    with pytest.raises(ValueError, match="时标"):
        ev.verify_archive(row, orig)
    row["offsets"][0] = .1
    row["results"]["D"]["excess_db"][1] += .5
    with pytest.raises(ValueError, match="历史指标"):
        ev.verify_archive(row, orig)


def test_pitch_is_song_weighted_while_peaks_are_event_weighted():
    def song(errors, hit):
        x = dict(excess_db=errors, contour_error_db=errors, within_50_cents_pct=hit, undetected_s=.1)
        return dict(results={k: x for k in ev.KEYS})
    table = ev.summarize([song([1., 2., 3.], 90.), song([7.], 80.)])
    assert table["E"]["pitch_pct"] == 85.
    assert table["D"]["over_6db"] == 1
    assert table["C"]["attack_count"] == 4
    assert table["A"]["contour_error_db"] == 3.25
