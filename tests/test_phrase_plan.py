import numpy as np
import pytest

from cover.phrase_plan import plan


def cents(y, f):
    return 1200*np.log2(y.astype(float)/f)


@pytest.mark.parametrize("n", [0, 1, 2, 17, 34, 35, 100])
def test_silence_and_short_inputs(n):
    x = np.zeros(n, dtype=np.float32)
    y, cues = plan(x)
    assert y.dtype == cues.dtype == np.float32
    assert cues.shape == (n, 4)
    assert not y.any() and not cues.any()
    x[1:5] = 247.
    y, cues = plan(x)
    np.testing.assert_array_equal(y, x)
    assert not cues[:, 3].any()
    assert np.logical_and(cues >= 0, cues <= 1).all()


def test_phrase_continues_past_consonant_but_resets_after_pause():
    note = np.full(150, 220., dtype=np.float32)
    x = np.r_[note, np.zeros(10), note, np.zeros(24), note].astype("f")
    original = x.copy()
    y, cues = plan(x)
    np.testing.assert_array_equal(x, original)
    assert np.array_equal(y > 0, x > 0)
    assert not cues[x == 0].any()
    assert .45 < cues[149, 0] < .5 < cues[160, 0] < .55
    assert cues[149, 1] > cues[0, 1] and cues[149, 2] == 0
    assert cues[309, 0] == cues[309, 2] == 1
    assert cues[334, 0] == cues[334, 2] == 0
    np.testing.assert_array_equal(y[:150], y[-150:])
    np.testing.assert_array_equal(y[147:179], x[147:179])


def test_release_and_pitch_are_separate_controls():
    x = np.full(300, 245., dtype="f")
    y, cues = plan(x)
    untouched, same = plan(x, vibrato=0.)
    np.testing.assert_array_equal(untouched, x)
    np.testing.assert_array_equal(same, cues)
    pitched, open_end = plan(x, release=0.)
    np.testing.assert_array_equal(y, pitched)
    assert not open_end[:, 2].any()
    assert cues[-1, 1] < open_end[-1, 1] < cues[150, 1]
    assert np.all(np.diff(cues[:, 2]) >= 0)
    assert not cues[:-30, 2].any()
    assert plan(x, release=2.)[1][-25, 2] > cues[-25, 2]


def test_vibrato_matures_on_sustains_and_preserves_centroid():
    x = np.full(200, 346., dtype="f")
    y, cues = plan(x)
    np.testing.assert_array_equal(y[:19], x[:19])
    np.testing.assert_array_equal(y[-3:], x[-3:])
    delta = cents(y, x)
    assert 8 < np.max(np.abs(delta)) < 12
    assert 4 < np.count_nonzero(np.diff(delta[50:150] > 0))/2 < 6
    assert abs(delta.mean()) < .001
    assert cues[100, 3] > .99
    assert np.max(np.abs(cents(plan(x, vibrato=2.)[0], x))) <= 18.001
    # Identical melody in a different key retains the same expressive plan.
    octave, cues2 = plan(2*x)
    np.testing.assert_allclose(octave, 2*y)
    np.testing.assert_allclose(cues2, cues, atol=1.e-5)


def test_existing_vibrato_retains_phase_without_stacking_a_second_cycle():
    t = np.arange(300) / 100.
    for depth in (20., 50.):
        before = depth*np.sin(2*np.pi*5.*t)
        x = (330.*np.exp2(before/1200.)).astype("f")
        y, cues = plan(x)
        inside = slice(60, -60)
        after = cents(y, 330.)[inside]
        assert cues[inside, 3].mean() > .9
        assert np.corrcoef(before[inside], after)[0, 1] > .995
        ratio = np.std(after)/np.std(before[inside])
        if depth == 20.:
            assert .98 < ratio < 1.02
        else:
            assert .65 < ratio < .94


@pytest.mark.parametrize("bend", [-700, -55, 55, 700])
def test_glides_and_new_note_attacks_are_untouched(bend):
    x = (247*np.exp2(np.linspace(0, bend, 200)/1200.)).astype("f")
    y, cues = plan(x)
    np.testing.assert_array_equal(y, x)
    assert not cues[:, 3].any()
    step = np.repeat(np.array([247., 330., 495.], dtype="f"), 110)
    shifted, _ = plan(step)
    for i in (110, 220):
        np.testing.assert_array_equal(shifted[i-6:i+14], step[i-6:i+14])


@pytest.mark.parametrize("f0", [[-1.], [np.nan], [np.inf], [[220.]]])
def test_invalid_pitch(f0):
    with pytest.raises(ValueError):
        plan(f0)


@pytest.mark.parametrize("kwargs", [{"vibrato": np.nan}, {"vibrato": 3}, {"release": -.5}])
def test_invalid_controls(kwargs):
    with pytest.raises(ValueError):
        plan([], **kwargs)
