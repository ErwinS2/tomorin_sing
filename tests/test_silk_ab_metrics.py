"""Synthetic audit controls: gain, darkened HF, selective attenuation and dropout."""
import json

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from training import silk_ab_metrics as ab

SR = ab.hm.SR


def stereo(x):
    return np.column_stack([x, x]).astype("f")


@pytest.fixture(scope="module")
def measured():
    t = np.arange(16*SR)/SR
    p = 2*np.pi*220*t
    phase = t % 4
    voiced = np.clip(np.minimum(phase-.2, 3.2-phase)*40, 0, 1)
    consonant = np.clip(np.minimum(phase-3.4, 3.85-phase)*40, 0, 1)
    low = voiced*(.15*np.sin(p) + .04*np.sin(2*p))
    harmonic = voiced*.018*np.sin(23*p)
    h = butter(6, (4800, 8500), btype="bandpass", fs=SR, output="sos")
    noise = sosfiltfilt(h, np.random.default_rng(42).normal(size=t.shape))
    hiss = voiced*.008*noise
    fricative = consonant*.07*noise
    a = stereo(low + harmonic + hiss + fricative)
    dark = stereo(low + .25*(harmonic + hiss + fricative))
    selective = stereo(low + harmonic + .25*hiss + fricative)
    selective[6*SR:round(6.2*SR)] = 0
    guide = np.pad(a, ((4*SR, 4*SR), (0, 0)))
    waves = dict(A_dry=a, B_dry=a*.5, C_dry=dark, D_dry=selective)
    return ab.analyze(guide, waves, step=0)


def test_keeps_exactly_300ms_but_does_not_join_short_intervals():
    mask = np.ones(90, bool)
    mask[[30, 60]] = False
    kept, runs = ab._long(mask)
    assert runs == [dict(offset_s=0., duration_s=.3)]
    np.testing.assert_array_equal(kept, np.arange(90) < 30)
    assert ab._long(~np.ones(90, bool))[1] == []


def test_dropouts_exclude_same_frames_for_every_variant(measured):
    json.dumps(measured, allow_nan=False)
    assert 9 < measured["matched_s"] < measured["reference_s"]
    assert measured["s_matched_s"] == measured["matched_s"]
    assert measured["analysis"]["D"]["dropout_s"] >= .19
    assert sum(run["duration_s"] for run in measured["runs"]) == pytest.approx(measured["matched_s"])
    for run in measured["runs"]:
        start, length = run["offset_s"], run["duration_s"]
        assert length >= .3 and (start+length <= 6 or start >= 6.2)


def test_global_gain_is_removed_including_for_unvoiced_highs(measured):
    b = measured["analysis"]["B"]
    assert b["unvoiced_s"] > 1
    for key, value in b.items():
        if key.endswith("_delta_db"):
            assert abs(value) < .001


def test_darkening_reduces_noise_and_peaks_equally(measured):
    c = measured["analysis"]["C"]
    for field in ("hf_nonperiodic", "hf_share", "hf_peak_share", "unvoiced_hf"):
        assert c[field+"_delta_db"] == pytest.approx(-12, abs=.3)
    assert abs(c["s_delta_db"]) < .1
    assert c["unvoiced_hf_drop_6db_pct"] > 95


def test_selective_suppression_preserves_peaks_and_consonants(measured):
    d = measured["analysis"]["D"]
    assert d["s_delta_db"] < -9
    assert abs(d["hf_peak_share_delta_db"]) < .5
    assert abs(d["unvoiced_hf_delta_db"]) < .1
    assert d["unvoiced_hf_drop_6db_pct"] == 0


def test_peak_band_is_actual_power_after_gap_correction():
    # 220 Hz and its 22nd partial have a 10:1 amplitude ratio. Only the
    # latter falls in the high band, so its true power share is 1/101.
    phase = 2*np.pi*220*np.arange(SR)/SR
    y = np.sin(phase) + .1*np.sin(22*phase)
    valid = np.ones(100, bool)
    bands, _ = ab._bands(y, np.full(100, 220.), valid)
    np.testing.assert_allclose(bands["hf_peak_share"][10:-10], -10*np.log10(101), atol=.02)
