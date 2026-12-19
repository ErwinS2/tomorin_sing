"""Known harmonics, level changes and noise bursts. No project audio required."""
import json

import numpy as np
import pytest

from training.harmonic_metrics import SR, analyze


def stereo(x):
    return np.column_stack((x, x)).astype("f")


def phrase(step=0, boost=False, phase=0., noise_gain=1.):
    # At +5 the three 4 s notes lie below C4, between C4 and G4, and above G4.
    x = np.zeros(16 * SR, "f")
    for i, pitch in enumerate((150, 221, 350)):
        t = np.arange(4*SR) / SR
        theta = 2*np.pi*pitch*2**(step/12)*t + phase
        amps = np.array([1., .45, .35, .25, .15, .12, .1, .08])
        if boost and i == 1:
            amps[1:4] *= 2.
        amps /= np.linalg.norm(amps)
        x[4*i*SR:4*(i+1)*SR] = .15*sum(a*np.sin((j+1)*theta) for j, a in enumerate(amps))
    x[12*SR:14*SR] = noise_gain*np.random.default_rng(6).normal(0, .05, 2*SR)
    return stereo(x)


def guide():
    return np.pad(phrase(), ((4*SR,4*SR), (0,0)))


@pytest.fixture(scope="module")
def result():
    a = phrase(5)
    return analyze(guide(), dict(A_dry=a, B_dry=a*.5, C_dry=phrase(5.12, phase=.8),
                                 D_dry=phrase(5, boost=True, noise_gain=.25)))


def test_original_metrics_gain_and_small_pitch_differences(result):
    json.dumps(result, allow_nan=False)
    rows = result["analysis"]
    assert result["reference_voiced_s"] == pytest.approx(12, abs=.15)
    for k in "ABC":
        assert rows[k]["within_50_cents_pct"] > 99
        assert rows[k]["undetected_s"] < .1
        assert rows[k]["vs_A"]["harmonic_shape_p90_db"] < .06
    for stat in ("quiet_median_db", "strong_median_db"):
        assert rows["B"][stat] - rows["A"][stat] == pytest.approx(-6.02, abs=.02)
    assert rows["B"]["vs_A"]["level_abs_median_db"] < .001
    assert rows["B"]["vs_A"]["unvoiced_hf_delta_db"] == pytest.approx(0, abs=.01)


def test_harmonic_gain_and_review_only_in_changed_register(result):
    a, d = (result["analysis"][k]["registers"] for k in "AD")
    for group in ("low", "mid", "high"):
        assert d[group]["seconds"] > 3.5
        delta = d[group]["h2_4_vs_h1_db"] - a[group]["h2_4_vs_h1_db"]
        assert delta == pytest.approx(6.02 if group == "mid" else 0., abs=.05)
        assert d[group]["h2_4_vs_h1_change_db"] == pytest.approx(delta, abs=.05)
    assert d["mid"]["h1_4_vs_h5_8_db"] > a["mid"]["h1_4_vs_h5_8_db"]
    points = result["review"]
    assert 1 <= len(points) <= 3
    for point in points:
        assert 4 <= point["offset_s"] <= 8 - point["duration_s"]
        assert point["harmonic_shape_db"] > 1
    assert np.all(np.diff(sorted(p["offset_s"] for p in points)) >= 1.5)


def test_unvoiced_high_frequency_attenuation(result):
    d = result["analysis"]["D"]["vs_A"]
    assert 1.7 < d["unvoiced_s"] <= 2.
    assert d["unvoiced_hf_delta_db"] == pytest.approx(-12.04, abs=.05)
    assert d["unvoiced_hf_drop_6db_pct"] > 95
    assert result["analysis"]["A"]["vs_A"]["unvoiced_hf_drop_6db_pct"] == 0


def test_wrong_octave_not_rewarded_and_weak_reference_excluded():
    ref = guide()
    ref[8*SR:12*SR] *= 1e-4
    ref[16*SR:18*SR] = 0
    a = phrase()
    r = analyze(ref, dict(A_dry=a, B_dry=a, C_dry=phrase(12), D_dry=a), step=0)
    assert r["reference_voiced_s"] == pytest.approx(8., abs=.15)
    assert r["analysis"]["C"]["within_50_cents_pct"] < 1
    assert r["analysis"]["C"]["vs_A"]["harmonic_shape_median_db"] is None
    assert r["analysis"]["B"]["registers"]["mid"]["h2_4_vs_h1_db"] is None
    assert r["analysis"]["B"]["vs_A"]["unvoiced_hf_delta_db"] is None
    assert r["review"] == []
    json.dumps(r, allow_nan=False)


def test_reject_bad_timing_and_missing_reference():
    with pytest.raises(ValueError):
        analyze(guide()[1:], {})
    with pytest.raises(ValueError):
        analyze(np.zeros((24*SR, 2), "f"), {})
    with pytest.raises(ValueError):
        analyze(guide(), {"A_dry": phrase(5)[:-1]})
