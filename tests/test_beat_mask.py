"""Deterministic stereo DSP tests. No separator, singer assets or GPU required."""
import numpy as np
import pytest
from scipy import signal

from cover import beat_mask as beat


SR = 44100


def stereo(x, scale=1.):
    return np.column_stack((x, scale*x)).astype("f")


def ratio(y, x):
    return float(np.sqrt(np.sum(y*y, dtype="d")/np.sum(x*x, dtype="d")))


@pytest.mark.parametrize("n", [0, 1, 2, 43, 511, 513, 2047, 2048, 2049])
def test_short_and_silent(n):
    x = np.zeros((n, 2), dtype="f")
    assert np.array_equal(beat.percussion(x), x)
    x[:] = np.random.default_rng(n).uniform(-.5, .5, size=x.shape)
    x.flags.writeable = False
    y = beat.percussion(x)
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    assert not np.shares_memory(x, y)
    assert np.allclose(y+(x-y), x, atol=1e-7)


@pytest.mark.parametrize("hz", [55., 82.4, 440., 4000., 7000., 12000.])
def test_stationary_tones_with_nonzero_boundary_phase_are_not_drums(hz):
    x = stereo(.3*np.sin(2*np.pi*hz*np.arange(SR)/SR+.37))
    y = beat.percussion(x)
    assert ratio(y, x) < .01
    assert ratio(y[3000:-3000], x[3000:-3000]) < .002


def test_piano_like_decays_keep_their_harmonic_ridges_in_the_residual():
    t = np.maximum(np.arange(SR)/SR-.2, 0.)
    x = stereo(sum(.3/i*np.sin(2*np.pi*220*i*t)*np.exp(-3*np.sqrt(i)*t) for i in range(1, 10)))
    p = beat.percussion(x)
    assert ratio(p, x) < .15
    assert ratio(p[SR//3:], x[SR//3:]) < .035


@pytest.mark.parametrize("scale", [1., -1., .5, 0.])
def test_stereo_link_preserves_joint_phase_and_impulse_timing(scale):
    hit = np.zeros(SR//2+137)
    hit[8765] = .85
    x = stereo(hit, scale)
    y = beat.percussion(x)
    assert y[:, 0].argmax() == hit.argmax()
    assert y[8765, 0] > .9*x[8765, 0]
    assert np.allclose(y[:, 1], y[:, 0]*scale, atol=1e-7)


def test_noise_hit_ring_and_low_sweep_survive():
    rng = np.random.default_rng(42)
    time = np.arange(SR)/SR
    noise = rng.normal(0., .1, len(time))
    t = np.maximum(time-.2, 0.)
    snare = noise*np.exp(-37*t)*(time >= .2)
    cymbal = signal.sosfilt(signal.butter(4, 4800, "highpass", fs=SR, output="sos"), noise)
    cymbal *= np.exp(-3*t)*(time >= .2)
    for source in (snare, cymbal):
        y = beat.percussion(stereo(source))[:, 0]
        assert .8 < ratio(y, source) <= 1.001
        assert np.corrcoef(source, y)[0, 1] > .95
    assert ratio(y[SR//2:], cymbal[SR//2:]) > .8
    kick = .5*np.sin(2*np.pi*(55*t+2*(1-np.exp(-60*t))))*np.exp(-16*t)
    p = beat.percussion(stereo(kick))[:, 0]
    attack = slice(SR//5, SR//5+round(.025*SR))
    assert ratio(p[attack], kick[attack]) > .55


def test_simultaneous_bass_noise_and_cross_block_boundaries(monkeypatch):
    rng = np.random.default_rng(12)
    t = np.arange(SR*4+237)/SR
    pitched = stereo(.28*np.sin(2*np.pi*108*t)+.18*np.sin(2*np.pi*260*t)
                     +.04*np.sin(2*np.pi*5000*t), .7)
    drums = rng.normal(0., .025, pitched.shape)
    for k in (25000, beat._BLOCK*beat._HOP-250, 160000):
        drums[k:k+4000] += rng.normal(0., .22, (4000, 2))*np.exp(-np.arange(4000)[:, None]/520)
    x = drums.astype("f")+pitched
    result = beat.percussion(x)
    for hz in (108, 260, 5000):
        phasor = np.exp(-2j*np.pi*hz*t)
        bleed = abs((phasor*result[:, 0]).mean()/(phasor*pitched[:, 0]).mean())
        assert bleed < .025
    assert np.corrcoef(result[:, 0], drums[:, 0])[0, 1] > .8
    monkeypatch.setattr(beat, "_BLOCK", 19)
    assert np.allclose(beat.percussion(x), result, atol=2e-7)
    swapped = beat.percussion(x[:, ::-1])
    assert np.allclose(swapped[:, ::-1], result, atol=2e-7)


def test_identity_mask_reconstructs_without_latency_or_internal_fades(monkeypatch):
    monkeypatch.setattr(beat, "_BLOCK", 8)
    monkeypatch.setattr(beat, "_mask", lambda z, first, length: np.ones_like(z[:, 0].real))
    x = np.random.default_rng(42).uniform(-.8, .8, (SR+17, 2)).astype("f")
    assert np.max(abs(beat.percussion(x)-x)) < 6e-7


def test_invalid_shape_or_late_nonfinite_input_is_rejected(monkeypatch):
    monkeypatch.setattr(beat, "_BLOCK", 8)
    with pytest.raises(ValueError):
        beat.percussion(np.zeros(2048, dtype="f"))
    with pytest.raises(ValueError):
        beat.percussion(np.zeros((2048, 2), dtype="d"))
    x = np.zeros((SR, 2), dtype="f")
    x[-1, 0] = np.inf
    with pytest.raises(ValueError):
        beat.percussion(x)
