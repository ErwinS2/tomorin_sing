import json

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from cover.onset_guard import process


SR = 44100


def syllable(start=.25, duration=1.):
    t = np.arange(round(duration * SR)) / SR
    gate = np.clip((t - start) / .012, 0, 1)
    y = (.25 * gate * np.sin(2 * np.pi * 220 * t)).astype("f")
    src = (.33 * gate * np.sin(2 * np.pi * 196 * t)).astype("f")
    pitch = np.where(t[::441] >= start, 196., 0.).astype("f")
    return t, y, src, pitch


def burst(t, center=.27, duration=.014, hz=8400):
    envelope = np.cos(np.pi * np.clip((t - center) / duration, -.5, .5)) ** 2
    return (.2 * envelope * np.sin(2 * np.pi * hz * t)).astype("f")


def stereo(src):
    return np.column_stack((src, -src))


@pytest.mark.parametrize("extra", [0, 1, 2])
def test_local_treble_reduction_preserves_body_timing_and_inputs(extra):
    t, vowel, src, pitch = syllable()
    y, guide = vowel + burst(t), stereo(src)
    pitch = np.pad(pitch, (0, extra), constant_values=196)
    original = [x.copy() for x in (y, guide, pitch)]
    out, info = process(y, guide, pitch)
    json.dumps(info, allow_nan=False)
    assert out.dtype == np.float32 and out.shape == y.shape
    assert info["count"] == len(info["events"]) == 1
    event = info["events"][0]
    assert abs(event["time_s"] - .27) < .004
    assert 0 < info["changed_ms"] <= 60
    assert 3 <= event["attenuation_db"] == info["peak_attenuation_db"] <= 6
    start, end = [round(event[k] * SR) for k in ("start_s", "end_s")]
    np.testing.assert_array_equal(out[:start], y[:start])
    np.testing.assert_array_equal(out[end:], y[end:])
    # The attack loses high energy while the voiced body and phase remain.
    treble_ratio = np.linalg.norm(out - vowel) / np.linalg.norm(y - vowel)
    assert .50 <= treble_ratio < .74
    low = sosfiltfilt(butter(6, 2500, fs=SR, output="sos"), out - y)
    assert np.max(np.abs(low)) < 1.e-5
    for x, old in zip((y, guide, pitch), original):
        np.testing.assert_array_equal(x, old)
    # Gains and polarity on the guide must not leak into the rendered stem.
    again, report = process(y, -guide * .5, pitch)
    np.testing.assert_array_equal(out, again)
    assert info == report


@pytest.mark.parametrize("duration,hz", [(.012, 8800), (.035, 5500), (.130, 7500)])
def test_matched_stop_or_fricative_with_small_timing_offset_is_untouched(duration, hz):
    t, vowel, src, pitch = syllable()
    y = vowel + burst(t, duration=duration, hz=hz)
    guide = stereo(src + burst(t, center=.26, duration=duration, hz=hz))
    out, info = process(y, guide, pitch)
    np.testing.assert_array_equal(out, y)
    assert info["events"] == []


def test_unvoiced_breath_long_fricative_and_mid_note_transient_are_bypassed():
    t, vowel, src, pitch = syllable()
    for y, f0, ref in [
        (vowel, pitch, src),
        (vowel + burst(t), pitch * 0, src),
        (vowel + burst(t, duration=.16), pitch, src),
        (vowel + burst(t, center=.6), pitch, src),
        (vowel + burst(t), pitch, src * 0),
    ]:
        out, info = process(y, stereo(ref), f0)
        np.testing.assert_array_equal(out, y)
        assert info["count"] == info["changed_ms"] == info["peak_attenuation_db"] == 0


def test_joined_pitch_across_a_new_syllable_and_chunk_boundary():
    t, vowel, src, pitch = syllable(start=9.98, duration=10.31)
    pitch[:] = 196
    y = vowel + burst(t, center=10.)
    out, info = process(y, stereo(src), pitch)
    assert info["count"] == 1
    assert abs(info["events"][0]["time_s"] - 10.) < .004
    assert np.isfinite(out).all()


@pytest.mark.parametrize("n", [0, 25, 44101, 44103])
def test_short_and_partial_frames(n):
    y = np.zeros(n, dtype="f")
    f0 = np.full((n + 440) // 441, 200.)
    if n == 44101:
        f0 = f0[:-1]  # 16 kHz resampling can round away the last sample.
    out, info = process(y, stereo(y), f0)
    np.testing.assert_array_equal(out, y)
    assert info["events"] == []


def test_rejects_misalignment_and_nonfinite_inputs():
    _, y, src, pitch = syllable()
    guide = stereo(src)
    for args in [(y, src, pitch), (y, guide[1:], pitch), (y, guide, pitch[4:]),
                 (y, guide, pitch + np.nan), (y, guide * np.nan, pitch), (y + np.nan, guide, pitch)]:
        with pytest.raises(ValueError):
            process(*args)
    with pytest.raises(ValueError):
        process(y, guide, pitch, sr=48000)
