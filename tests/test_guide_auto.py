import json

import numpy as np
import pytest

from cover.audio import SR
from cover.guide_auto import enhance


def guide(hz=180):
    t = np.arange(6 * SR) / SR
    x = (.30 * np.sin(2 * np.pi * hz * t)).astype("f")
    f0 = np.full(600, hz, dtype="f")
    x[SR * 2:SR * 4] = 0
    f0[200:400] = 0
    return x, f0


def delta_db(a, b):
    return 20 * np.log10(np.linalg.norm(a) / np.linalg.norm(b))


@pytest.mark.parametrize("channels", [0, 1, 2])
@pytest.mark.parametrize("hz", [55, 220, 480])
def test_clean_audio_is_sample_identical_and_stats_are_json(channels, hz):
    x, f0 = guide(hz)
    if channels:
        x = np.tile(x[:, None], (1, channels))
    report = {"name": "guide"}
    out = enhance(x, f0, report)
    assert out.dtype == np.float32 and out.shape == x.shape
    np.testing.assert_array_equal(out, x)
    assert report["name"] == "guide" and report["applied"] is False
    assert report["lowcut_hz"] == report["gaps"] == report["phrases"] == 0
    json.dumps(report, allow_nan=False)


def test_rumble_reduced_without_destructive_normalization_or_phase_shift():
    x, f0 = guide()
    hum = .060 * np.sin(2 * np.pi * 25 * np.arange(len(x)) / SR)
    lead = np.column_stack([x + hum, .5 * (x + hum)]).astype("f")
    report = {}
    out = enhance(lead, f0, report)
    assert report["applied"] and 35 <= report["lowcut_hz"] <= 45
    middle = slice(SR // 2, SR + SR // 2)
    error = out[middle, 0] - x[middle]
    assert delta_db(error, hum[middle]) < -30
    np.testing.assert_allclose(out[:, 1], out[:, 0] * .5, atol=1e-6)
    assert np.argmax(np.correlate(out[:1000, 0], x[:1000], mode="full")) == 999


def test_long_steady_bleed_reduced_but_adjacent_consonants_are_preserved():
    x, f0 = guide()
    rng = np.random.default_rng(7)
    gap = slice(2*SR, 4*SR)
    x[gap] = rng.normal(0, .003, 2*SR)
    x[2*SR:2*SR+SR//8] *= 12
    original, pitch = x.copy(), f0.copy()
    stats = {}
    y = enhance(x, f0, stats)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(f0, pitch)
    assert stats["gaps"] == 1
    center = slice(3*SR-SR//4, 3*SR+SR//4)
    assert -6.01 < delta_db(y[center], x[center]) < -5.99
    np.testing.assert_array_equal(x[:2*SR+SR//5], y[:2*SR+SR//5])
    np.testing.assert_array_equal(x[4*SR-SR//5:], y[4*SR-SR//5:])


def test_brief_breath_and_loud_unvoiced_sound_are_bypassed():
    x, f0 = guide()
    rng = np.random.default_rng(2)
    x[2*SR:2*SR+SR//4] = rng.normal(0, .002, SR//4)
    x[3*SR:4*SR] = rng.normal(0, .04, SR)
    np.testing.assert_array_equal(enhance(x, f0), x)


def test_out_of_range_pitch_is_not_assumed_to_be_a_gap():
    x, f0 = guide()
    x[2*SR:4*SR] = np.sin(2*np.pi*1070*np.arange(2*SR)/SR) * .005
    f0[200:400] = 1070
    np.testing.assert_array_equal(enhance(x, f0), x)


def test_stereo_boost_respects_either_channel_peak():
    x, f0 = guide()
    x[4*SR:] *= .12
    stereo = np.column_stack([x, x])
    stereo[5*SR, 1] = .99
    y = enhance(stereo, f0)
    assert np.max(np.abs(y)) == np.max(np.abs(stereo))
    assert np.all(np.abs(y) <= np.abs(stereo) * (10**(3/20) + 1e-6))


def test_phrase_lift_is_bounded_protects_noise_and_preserves_strong_notes():
    x, f0 = guide()
    x[4*SR:] *= .12
    x[5*SR:5*SR+SR//5] = np.random.default_rng(123).normal(0, .02, SR//5)
    f0[445:450] = 0
    stats = {}
    y = enhance(x, f0, stats)
    assert stats["phrases"] == 1 and stats["max_phrase_gain_db"] == 3
    np.testing.assert_array_equal(x[:4*SR], y[:4*SR])
    np.testing.assert_array_equal(x[5*SR:5*SR+SR//5], y[5*SR:5*SR+SR//5])
    np.testing.assert_array_equal(x[445*441:450*441], y[445*441:450*441])
    part = slice(5*SR+SR//2, 5*SR+3*SR//4)
    assert 2.99 < delta_db(y[part], x[part]) < 3.01


def test_voice_matching_a_noisy_floor_is_not_lifted():
    x, f0 = guide()
    x[4*SR:] *= .12
    x[2*SR:4*SR] = np.random.default_rng(123).normal(0, .018, 2*SR)
    report = {}
    y = enhance(x, f0, report)
    assert report["phrases"] == 0
    np.testing.assert_array_equal(x[4*SR:], y[4*SR:])


def test_no_pitch_silence_and_invalid_inputs():
    x, f0 = guide()
    np.testing.assert_array_equal(enhance(x, f0 * 0), x)
    np.testing.assert_array_equal(enhance(x * 0, f0), x * 0)
    for lead, pitch in [(x, f0[:-2]), (x, f0[:, None]), (x[:0], f0[:0]),
                        (np.stack([x, x, x], 1), f0), (x * np.nan, f0), (x, f0 * np.nan)]:
        with pytest.raises(ValueError):
            enhance(lead, pitch)


@pytest.mark.parametrize("tail", [1, 2, 440, 441, 442, 881, 882])
def test_alignment_after_16k_resampling(tail):
    x, pitch = guide()
    n = SR + tail
    frames = (round(n * 16000 / SR) + 319) // 320 * 2
    y = enhance(x[:n], pitch[:frames])
    assert y.shape == (n,) and y.dtype == np.float32
