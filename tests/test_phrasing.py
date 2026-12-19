import json

import numpy as np
import pytest

from cover.phrasing import HOP, SR, protect, refine


def singing(hz=250, n=100):
    phase = np.arange(n * HOP) * (2 * np.pi * hz / SR)
    x = .3 * np.sin(phase) + .12 * np.sin(2 * phase)
    return x.astype("f"), np.full(n, hz, dtype="f")


@pytest.mark.parametrize("hz", [80, 205, 440, 702, 980])
@pytest.mark.parametrize("duration", [2, 3, 4, 5])
def test_recover_only_missing_frames(hz, duration):
    x, pitch = singing(hz)
    true = pitch.copy()
    pitch[30:30+duration] = 0
    before = x.copy(), pitch.copy()
    out, stats = refine(x, pitch)
    assert stats == dict(candidates=1, filled_gaps=1, filled_frames=duration)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, true)
    np.testing.assert_array_equal(x, before[0])
    np.testing.assert_array_equal(pitch, before[1])
    json.dumps(stats, allow_nan=False)


def test_interpolate_in_log_hz_keep_vibrato_and_bends_elsewhere():
    x, pitch = singing()
    pitch[25:30] = 245
    pitch[30:33] = 0
    pitch[33:38] = 255
    pitch[50:70] += 13*np.sin(np.arange(20)/2)
    out, _ = refine(x, pitch)
    np.testing.assert_allclose(out[30:33], np.geomspace(245, 255, 5)[1:-1])
    np.testing.assert_array_equal(out[pitch > 0], pitch[pitch > 0])


@pytest.mark.parametrize("left,stop", [(0, 3), (1, 4), (96, 98), (97, 100), (35, 36), (35, 41)])
def test_leave_edges_and_other_gap_lengths_unchanged(left, stop):
    x, pitch = singing()
    pitch[left:stop] = 0
    result, stats = refine(x, pitch)
    np.testing.assert_array_equal(result, pitch)
    assert stats["filled_frames"] == 0


@pytest.mark.parametrize("kind", ["quiet", "silence", "speech_noise", "step", "octave", "harmonic", "off_pitch", "wobble"])
def test_abstain_on_competing_evidence(kind):
    x, pitch = singing()
    pitch[30:34] = 0
    gap = slice(HOP*30, HOP*34)
    if kind == "quiet":
        x[gap] *= .06
    elif kind == "silence":
        x[gap] = 0
    elif kind == "speech_noise":
        x[gap] = np.random.default_rng(45).normal(0, .3, 4*HOP)
    elif kind == "step":
        pitch[34:] = 300
    elif kind == "wobble":
        pitch[28] = 340
    else:
        hz = dict(octave=500, harmonic=750, off_pitch=265)[kind]
        x[gap] = singing(hz)[0][gap]
    out, stats = refine(x, pitch)
    assert stats["filled_gaps"] == 0
    np.testing.assert_array_equal(out, pitch)


def test_protect_voiced_fricative_breath_and_transition_without_changing_voiced_interiors():
    x, pitch = singing()
    x[20*HOP:30*HOP] = np.random.default_rng(14).normal(0, .13, 10*HOP)
    x[60*HOP:70*HOP] = np.random.default_rng(15).normal(0, .05, 10*HOP)
    pitch[60:70] = 0
    orig = x.copy(), pitch.copy()
    gain = protect(x, pitch)
    assert gain.shape == pitch.shape and gain.dtype == np.float32
    assert np.all((gain >= .6) & (gain <= 1))
    assert gain[24] < .8 and .79 < gain[65] < .95
    assert gain[57] > gain[58] > gain[59]
    assert gain[70] < gain[71] < gain[72]
    assert (gain[:18] == 1).all() and (gain[75:] == 1).all()
    np.testing.assert_array_equal(x, orig[0])
    np.testing.assert_array_equal(pitch, orig[1])
    np.testing.assert_array_equal(gain, protect(.5*x, pitch))


def test_one_consonant_inside_an_otherwise_periodic_gap_prevents_fill():
    x, pitch = singing(440)
    pitch[30:35] = 0
    x[32*HOP:33*HOP] = np.random.default_rng(13).normal(0, .1, HOP)
    np.testing.assert_array_equal(refine(x, pitch)[0], pitch)


def test_bright_harmonic_is_not_automatically_a_fricative():
    x, pitch = singing(400)
    x += .60*np.sin(np.arange(len(x))*(2*np.pi*4000/SR))
    np.testing.assert_array_equal(protect(x, pitch), np.ones_like(pitch))


def test_short_and_silent_inputs():
    for n in (1, 2, 3, 100):
        x, pitch = np.zeros(n * HOP), np.zeros(n, dtype="f")
        np.testing.assert_array_equal(refine(x, pitch)[0], pitch)
        np.testing.assert_array_equal(protect(x, pitch), np.ones_like(pitch))


@pytest.mark.parametrize("fn", [refine, protect])
def test_reject_invalid_inputs(fn):
    x, pitch = singing()
    for a, b in [(x, pitch[:-1]), (x[:-1], pitch), (x[:, None], pitch), (x, pitch[:, None]),
                 (x[:0], pitch[:0]), (x*np.nan, pitch), (x, pitch*np.inf), (x, -pitch)]:
        with pytest.raises(ValueError):
            fn(a, b)
