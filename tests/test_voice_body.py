import numpy as np
import pytest

from cover.audio import SR
from cover.voice_body import HOP, MAX_BOOST_DB, lift_voice


@pytest.fixture
def song():
    t = np.arange(SR) / SR
    vowel = np.sin(2*np.pi*240*t)
    noise = np.random.default_rng(11).normal(0, .07, SR)
    stem = np.concatenate([.6*vowel, .2*vowel, .1*vowel, noise, noise,
                           .001*vowel, .6*vowel]).astype("f")
    f0 = np.full(len(stem)//HOP, 240., "f")
    f0[200:400] = 0
    return stem, f0


def test_gain_is_optional_bounded_and_only_lifts_quiet_voiced_audio(song):
    x, f0 = song
    assert lift_voice(x, None) is x
    orig, pitch = x.copy(), f0.copy()
    y = lift_voice(x, f0, enabled=True)
    assert x.shape == y.shape and x.dtype == y.dtype
    np.testing.assert_array_equal(x, orig)
    np.testing.assert_array_equal(f0, pitch)
    # Strong vowel, weak vowel, unvoiced tonal leakage, breath, noisy
    # consonant with false-positive F0, near silence, strong vowel.
    for second in (0, 2, 3, 4, 5, 6):
        area = slice(second*SR+SR//3, second*SR+2*SR//3)
        np.testing.assert_array_equal(y[area], x[area])
    weak = slice(SR+SR//3, SR+2*SR//3)
    gain = 20*np.log10(np.linalg.norm(y[weak])/np.linalg.norm(x[weak]))
    assert 1.8 < gain <= MAX_BOOST_DB + 1e-4
    assert np.all(np.abs(y) <= np.abs(x) * (10**(MAX_BOOST_DB/20) + 1e-6))


def test_no_interpolation_leakage_to_single_unvoiced_frame_or_pause(song):
    x, f0 = song
    f0[149] = 0
    y = lift_voice(x, f0, enabled=True)
    unchanged = np.repeat(f0 == 0, HOP)
    np.testing.assert_array_equal(y[unchanged], x[unchanged])


def test_cannot_create_singing_from_silence_or_noise(song):
    x, f0 = song
    np.testing.assert_array_equal(lift_voice(x, 0*f0, enabled=True), x)
    assert not lift_voice(0*x, f0, enabled=True).any()
    f0[:] = 0
    f0[130:147] = 220
    np.testing.assert_array_equal(lift_voice(x, f0, enabled=True), x)


def test_peak_limit_without_clipping_existing_float_overloads(song):
    x, f0 = song
    x[132*HOP] = -.96
    x[167*HOP] = 1.09
    y = lift_voice(x, f0, enabled=True)
    assert abs(y[132*HOP]) <= .97001
    assert y[167*HOP] == x[167*HOP]


@pytest.mark.parametrize("tail", [0, 1, 2, 440, 441, 442, 881, 882])
def test_alignment_follows_voice_analyze_resampling(song, tail):
    x, f0 = song
    size = 2 * SR + tail
    frames = (round(size*16000/SR)+319)//320*2
    y = lift_voice(x[:size], f0[:frames], enabled=True)
    assert len(y) == size and np.isfinite(y).all()


def test_bad_alignment_shapes_and_nonfinite_input(song):
    x, f0 = song
    for signal, hz in ((x, f0[:-8]), (x[:, None], f0), (x, np.full_like(f0, np.nan))):
        with pytest.raises(ValueError):
            lift_voice(signal, hz, enabled=True)
