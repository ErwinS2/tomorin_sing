import numpy as np
import pytest

from cover.guide_prep import prepare_guide


def guide():
    levels = np.repeat([.60, .12, .002, .12, .60], 16000)
    x = (np.sin(2 * np.pi * 200 * np.arange(len(levels)) / 16000) * levels).astype("f")
    f0 = np.full(500, 200, dtype="f")
    f0[300:400] = 0
    return x, f0


def test_default_guide_is_exact_bypass():
    x, f0 = guide()
    assert prepare_guide(x, f0) is x
    assert prepare_guide(x, None, enabled=False) is x


def test_only_lifts_weak_voiced_phrases():
    x, f0 = guide()
    original = x.copy()
    pitch = f0.copy()
    out = prepare_guide(x, f0, enabled=True)
    np.testing.assert_array_equal(original, x)
    np.testing.assert_array_equal(pitch, f0)
    assert out.dtype == x.dtype and out.shape == x.shape
    delta = out - original
    for second in (0, 2, 3, 4):
        assert not delta[second*16000+4000:second*16000+12000].any()
    area = slice(20000, 28000)
    change_db = 20*np.log10(np.linalg.norm(out[area])/np.linalg.norm(x[area]))
    assert 1.8 < change_db < 2.6


def test_guide_does_not_recover_silence_or_unvoiced_noise():
    x, f0 = guide()
    x[:] = 0
    assert not prepare_guide(x, f0, enabled=True).any()
    noise = np.random.default_rng(42).normal(0, .03, len(x)).astype("f")
    np.testing.assert_array_equal(noise, prepare_guide(noise, 0*f0, enabled=True))


def test_guide_protects_peaks_and_stays_finite():
    x, f0 = guide()
    x[24487] = -.88
    out = prepare_guide(x, f0, enabled=True)
    assert np.isfinite(out).all()
    assert np.max(np.abs(out)) <= .98
    assert abs(float(x[24487] - out[24487])) < .01


def test_guide_rejects_bad_frame_alignment_and_nonfinite_values():
    x, f0 = guide()
    for samples, pitch in ((x[:-1], f0), (x[:, None], f0), (x, f0[:-1])):
        with pytest.raises(ValueError):
            prepare_guide(samples, pitch, enabled=True)
    f0[7] = np.nan
    with pytest.raises(ValueError):
        prepare_guide(x, f0, enabled=True)
