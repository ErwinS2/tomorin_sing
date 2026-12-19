"""CPU-only checks using known pitches, synthetic attacks and exactly summed stems."""
import json

import numpy as np
import pytest

from training.mix_evaluate import analyze, mix_stats


SR = 44100


def tone(hz, *, sr=SR, length=1.2):
    t = np.arange(round(sr*length))/sr
    y = sum(.08*np.sin(2*np.pi*f*t) for f in np.atleast_1d(hz))
    return np.column_stack((y, y)).astype("f")


def test_pitch_compares_a_polyphonic_target_without_channel_cancellation():
    hz = np.array([196., 246.94, 293.66])
    x = tone(hz)
    new = tone(hz*2**(5/12))
    new[:, 1] *= -1
    report = analyze(x, x*.4, new, 5)
    json.dumps(report, allow_nan=False)
    old, candidate = report["old"]["pitch"], report["new"]["pitch"]
    assert candidate["dominant_peak_shift_st"] == pytest.approx(5., abs=.025)
    assert candidate["target_chroma_cosine"] > .995
    assert old["target_chroma_cosine"] < candidate["target_chroma_cosine"]
    assert old["unchanged_chroma_cosine"] > .995
    assert candidate["peak_match_50c_pct"] > 99.
    assert candidate["median_abs_cents"] < 2.
    assert old["peak_match_50c_pct"] < 10.
    assert report["backing"]["stereo"]["lr_corr"] == pytest.approx(1.)
    stereo = report["new"]["stereo"]
    assert stereo["lr_corr"] == pytest.approx(-1.)
    assert stereo["side_energy_pct"] == pytest.approx(100.)
    assert stereo["negative_corr_pct"] == pytest.approx(100.)
    assert stereo["median_abs_corr_change"] == pytest.approx(2.)


def test_chroma_alone_cannot_identify_an_octave_error():
    sr = 16000
    y = tone(220., sr=sr)
    out = analyze(y, y, tone(440., sr=sr), 12, sr=sr)
    old, new = (out[key]["pitch"] for key in ("old", "new"))
    assert old["target_chroma_cosine"] > .999
    assert old["peak_match_50c_pct"] == 0.
    assert old["median_abs_cents"] is None
    assert new["peak_match_50c_pct"] == pytest.approx(100.)
    assert new["dominant_peak_shift_st"] == pytest.approx(12., abs=.01)
    assert out["events_s"] == []


def test_reference_events_detect_delay_and_lost_attacks_with_level_change():
    x = np.zeros((SR*2, 2), dtype="f")
    rng = np.random.default_rng(1)
    burst = rng.normal(0., .2, (2400, 2))*np.exp(-np.arange(2400)[:, None]/400)
    for i in (10000, 26000, 46000, 69000):
        x[i:i+len(burst)] = burst
    delay = 6*round(.0025*SR)
    old = np.pad(x, ((delay, 0), (0, 0)))[:len(x)]
    old[68000:] = 0.
    report = analyze(x, old, x*.35, 0)
    previous, candidate = (report[k]["transients"] for k in ("old", "new"))
    assert candidate["count"] == previous["count"] == 4
    assert candidate["retained_pct"] == 100.
    assert previous["retained_pct"] == 75.
    assert previous["median_timing_ms"] == pytest.approx(15., abs=.1)
    assert candidate["median_abs_timing_ms"] == pytest.approx(0.)
    assert candidate["median_crest_change_db"] == pytest.approx(0., abs=1e-4)
    assert report["backing"]["dbtp"] - report["new"]["dbtp"] == pytest.approx(-20*np.log10(.35), abs=.001)


def test_longer_decay_is_a_crest_change_even_if_attack_counts_match():
    y = tone(199., length=2.)*.25
    broad = y.copy()
    rng = np.random.default_rng(5)
    for i in range(10000, len(y)-4400, 20000):
        hit = rng.normal(size=(4400, 2))*.2
        t = np.arange(len(hit))[:, None]
        y[i:i+len(hit)] += hit*np.exp(-t/150)
        broad[i:i+len(hit)] += hit*np.exp(-t/1800)*.3
    result = analyze(y, broad, y, 0)
    before, after = (result[k]["transients"] for k in ("old", "new"))
    assert before["matched"] == after["matched"] == 4
    assert before["median_crest_change_db"] < -3
    assert after["median_crest_change_db"] == pytest.approx(0.)


def test_mix_stats_respect_master_gain_and_flag_a_missing_stem_gain():
    band = tone([1600., 2300.])
    wet = .5*band
    mix = band+wet
    report = mix_stats(mix, wet, band)
    json.dumps(report, allow_nan=False)
    assert report["vocal_minus_band_lu"] == pytest.approx(-6.0206, abs=.001)
    for name in ("vocal_minus_band_db_median", "p10", "p90", "presence_1_4khz_db_median"):
        assert report["active"][name] == pytest.approx(-6.0206, abs=.001)
    assert report["reconstruction"]["max_abs_error"] < 1e-7
    mismatch = mix_stats(mix, wet, band*.9)
    assert mismatch["reconstruction"]["max_abs_error"] > .01
    assert report["dbtp"] == pytest.approx(20*np.log10(.24), abs=.05)


def test_missing_audio_does_not_count_as_matched_or_create_nan():
    x = tone(220.)
    silent = np.zeros_like(x)
    report = analyze(x, silent, x, 0)
    assert report["old"]["pitch"]["peak_match_50c_pct"] == 0.
    assert report["old"]["stereo"]["lr_corr"] is None
    assert report["old"]["lufs"] is None
    assert report["new"]["transients"]["retained_pct"] is None
    blank = analyze(silent, silent, silent, 0)
    assert blank["new"]["pitch"]["peak_match_50c_pct"] is None
    wet_only = mix_stats(x, x, silent)
    assert wet_only["vocal_minus_band_lu"] is None
    assert wet_only["active"]["windows"] == 0
    assert wet_only["active"]["vocal_minus_band_db_median"] is None
    json.dumps([report, blank, wet_only], allow_nan=False)


def test_refuse_invalid_inputs_and_keep_floats_unchanged():
    x = tone(400.)
    bad = x.copy()
    bad[1, 1] = np.nan
    for sample in (x[:, 0], x[:-1], bad, x.astype("i")):
        with pytest.raises(ValueError):
            analyze(x, x, sample, 2)
        with pytest.raises(ValueError):
            mix_stats(x, sample, x)
    with pytest.raises(ValueError):
        analyze(x, x, x, np.inf)
    x.flags.writeable = False
    report = mix_stats(x, x*.5, x*.5)
    assert report["reconstruction"]["max_abs_error"] == 0.
