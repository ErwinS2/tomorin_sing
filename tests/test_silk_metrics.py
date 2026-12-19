"""Synthetic voiced phrases with independently controlled buzz, hiss and clicks."""
import json

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from training import silk_metrics as silk

SR = silk.SR


def stereo(x):
    return np.column_stack([x, x]).astype("f")


@pytest.fixture(scope="module")
def measured():
    t = np.arange(16*SR)/SR
    gate = np.clip(np.minimum((t-.5)%5, 4-(t-.5)%5)*50, 0., 1.)
    phase = 2*np.pi*220*t
    vowel = .15*np.sin(phase) + .04*np.sin(2*phase) + .02*np.sin(3*phase)
    clean = gate*(vowel + .005*np.sin(22*phase))
    # Preserve F0, vary the relative strength of H2 and add aperiodic HF energy.
    hiss = sosfiltfilt(butter(4, (5100, 8500), fs=SR, btype="bandpass", output="sos"),
                       np.random.default_rng(4).normal(0, .015, len(t)))
    scratch = clean + gate*(.033*np.sin(2*np.pi*19*t)*np.sin(2*phase) + hiss)
    scratch[round(SR*3.545)] += .85
    scratch[round(SR*5.515)] -= .9
    a = stereo(scratch)
    guide = np.pad(stereo(clean), ((4*SR,4*SR), (0,0)))
    waves = dict(A_dry=a, B_dry=a*.5, C_dry=np.zeros_like(a), D_dry=stereo(clean))
    result = silk.analyze(guide, waves, step=0)
    original = silk.hm.analyze(guide, waves, step=0)
    return result, original


def test_original_results_and_json(measured):
    result, old = measured
    assert result["analysis"] == old["analysis"]
    assert result["harmonic_review"] == old["review"]
    assert result["reference_voiced_s"] == old["reference_voiced_s"]
    json.dumps(result, allow_nan=False)


def test_grain_tracks_periodic_motion_hiss_and_boundary_clicks(measured):
    rows = measured[0]["grain"]
    a, d = rows["A"]["stable"], rows["D"]["stable"]
    assert a["periodic_s"] > 9
    assert a["harmonic_wobble_p90_db"] > d["harmonic_wobble_p90_db"] + 1.
    assert a["hf_nonperiodic_db"] > d["hf_nonperiodic_db"] + 15
    assert d["hf_nonperiodic_db"] < d["hf_share_db"] - 15
    for name in ("stable", "boundary"):
        assert rows["A"][name]["transient_events"] >= 1
        assert rows["D"][name]["transient_events"] == 0


def test_static_gain_does_not_change_grain_and_silence_is_not_a_win(measured):
    rows = measured[0]["grain"]
    for name in ("stable", "boundary"):
        assert rows["A"][name] == pytest.approx(rows["B"][name], abs=.001)
        muted = rows["C"][name]
        assert muted["dropout_s"] == muted["reference_s"] > 0
        assert muted["scored_s"] == 0 and muted["transient_events"] is None
    assert rows["C"]["stable"]["harmonic_wobble_p90_db"] is None
    assert rows["C"]["stable"]["hf_nonperiodic_db"] is None


def test_review_locates_A_click_and_measures_same_time_in_D(measured):
    spots = measured[0]["review"]
    assert 1 <= len(spots) <= 3
    assert any(s["metric"] == "transient" and abs(s["event_s"] - 3.545) < .02
               and s["change_db"] < -6 for s in spots)
    for spot in spots:
        assert 0 <= spot["offset_s"] <= spot["event_s"] < spot["offset_s"]+spot["duration_s"] <= 16


def test_vibrato_alone_is_not_harmonic_wobble_or_strong_interharmonic_noise():
    t = np.arange(3*SR)/SR
    phase = 2*np.pi*220*t - 1.4*np.cos(2*np.pi*5*t)
    y = .15*np.sin(phase) + .045*np.sin(2*phase) + .01*np.sin(23*phase)
    hz = 220 + 7*np.sin(2*np.pi*5*t[::silk.HOP])
    valid = (t[::silk.HOP] > .1) & (t[::silk.HOP] < 2.9)
    wobble, noise, share = silk._periodic(y, hz, valid)
    core = slice(20, -20)
    assert np.percentile(wobble[core], 95) < .1
    assert np.median(noise[core]) < np.median(share[core]) - 20


def test_short_dropouts_are_removed_from_all_paired_denominators():
    ok = np.ones(100, bool)
    missing = ok.copy()
    missing[39:42] = False
    scored = silk._matched(ok, {"A": ok, "D": missing})
    np.testing.assert_array_equal(scored["A"], missing)
    np.testing.assert_array_equal(scored["D"], missing)
