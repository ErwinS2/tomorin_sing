import numpy as np
import pytest

from cover import formant


def vowel(f0=100, sr=44100):
    """A harmonic source filtered by three distinct resonances."""
    freq = np.arange(f0, 7800, f0)
    gain = .005 + sum(np.exp(-.5*((freq-center)/width)**2)
                      for center, width in [(600, 95), (1500, 120), (2700, 140)])
    gain /= (freq/1000)**.6
    phase = np.random.default_rng(22).uniform(0, 2*np.pi, len(freq))
    t = np.arange(sr*2)/sr
    v = sum(a*np.sin(2*np.pi*f*t+p) for a, f, p in zip(gain, freq, phase))
    return (.5*v/np.max(np.abs(v))).astype("f")


@pytest.mark.parametrize("step", [-1.5, 1.5])
@pytest.mark.parametrize("sr", [16000, 44100])
def test_resonance_centers_move_without_retuning(step, sr):
    x = vowel(sr=sr)
    y = formant.shift_formants(x, step, sr)
    # One second of steady state gives one hertz per bin.
    power = np.abs(np.fft.rfft(y[sr//2:sr//2+sr]))**2
    assert power[60:145].argmax()+60 == 100
    bins = np.flatnonzero(power > .01*power.max())
    assert len(bins) >= 6 and np.all(bins % 100 == 0)
    for lo, hi, center in [(300, 1000, 600), (1000, 2050, 1500), (2050, 3800, 2700)]:
        measured = np.average(np.arange(lo, hi), weights=power[lo:hi])
        assert measured == pytest.approx(center*2**(step/12), rel=.035)
    assert abs(20*np.log10(y.std()/x.std())) < .25


@pytest.mark.parametrize("f0", [195, 410, 610])
def test_high_notes_and_block_seams(f0, monkeypatch):
    x = vowel(f0)[:-213]
    original = x.copy()
    y = formant.shift_formants(x, -3)
    assert np.isfinite(y).all() and y.shape == x.shape and y.dtype == np.float32
    assert abs(20*np.log10(y.std()/x.std())) < .5
    np.testing.assert_array_equal(x, original)
    # Compare short overlapping batches against a single uninterrupted pass.
    monkeypatch.setattr(formant, "_BLOCK", 1000)
    np.testing.assert_allclose(y, formant.shift_formants(x, -3), atol=1e-6)
    spec = np.abs(np.fft.rfft(y[11025:55125]))
    # On the highest note the fundamental may dominate all other harmonics.
    assert np.max(spec[np.arange(len(spec)) % f0 != 0]) < .005*spec.max()
    assert np.count_nonzero(spec[f0::f0] > .01*spec.max()) >= 2


def test_bypass_unvoiced_and_silent_passages():
    x = vowel()
    assert formant.shift_formants(x, 0) is x
    x[:18000] = 0
    x[-18000:] = np.random.default_rng(73).normal(0, .02, 18000)
    y = formant.shift_formants(x, 3)
    np.testing.assert_array_equal(y[:15000], x[:15000])
    np.testing.assert_array_equal(y[-15000:], x[-15000:])
    for n in [0, 1, 137, 4096]:
        silence = np.zeros(n, "f")
        np.testing.assert_array_equal(formant.shift_formants(silence, 1), silence)


def test_invalid_input():
    for step in [np.nan, np.inf, -3.1, 3.01, None]:
        with pytest.raises(ValueError, match="共振峰"):
            formant.shift_formants(np.ones(32, "f"), step)
    for bad in [np.ones((32, 2)), np.array([np.nan]), np.array([np.inf])]:
        with pytest.raises(ValueError, match="单声道"):
            formant.shift_formants(bad, 1)
    with pytest.raises(ValueError, match="采样率"):
        formant.shift_formants(np.ones(32, "f"), 1, 0)
