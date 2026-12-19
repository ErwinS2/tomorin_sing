import numpy as np
import pytest

from cover.conditions import acoustic_features


@pytest.mark.parametrize("sr", [16000, 40000])
def test_pitch_uses_target_hz_and_distinguishes_unvoiced_from_220_hz(sr):
    pitch = np.array([0, 110, 220, 221, 440, 880], dtype="f")
    wave = np.full(len(pitch) * (sr // 100), .1, dtype="f")
    wave.flags.writeable = pitch.flags.writeable = False
    out = acoustic_features(wave, sr, pitch)
    assert out.shape == (len(pitch), 3) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, 0], [0, -1, 0, np.log2(221 / 220), 1, 2])
    np.testing.assert_array_equal(out[:, 1], [0, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(out[:, 2], 0, atol=1e-7)
    raised = acoustic_features(wave, sr, pitch * 2**(5 / 12))
    np.testing.assert_allclose(raised[1:, 0] - out[1:, 0], 5 / 12, atol=2e-7)
    np.testing.assert_array_equal(raised[:, 1:], out[:, 1:])
    assert raised[0, 0] == 0


def test_energy_matches_frame_rms_at_both_rates_and_is_gain_independent():
    amplitudes = np.full(101, .2)
    amplitudes[50] = .02
    pitch = np.zeros(101)  # Keep unpitched consonant dynamics.
    reference = np.sqrt((50 * .2**2 + .02**2) / 51)
    for sr, gain in [(16000, 1.), (40000, .25)]:
        carrier = np.sin(np.arange(sr // 100) * (2 * np.pi * 300 / sr))
        wave = (amplitudes[:, None] * carrier * gain).ravel()
        energy = acoustic_features(wave, sr, pitch)[:, 2]
        expected = np.zeros_like(energy)
        expected[25:76] = np.log10(amplitudes[25:76] / reference)
        np.testing.assert_allclose(energy, expected, atol=1e-7)


def test_energy_depends_only_on_the_nearest_25_frames_on_each_side():
    rng = np.random.default_rng(67)
    x = rng.normal(0, .03, 240 * 160).astype("f")
    pitch = np.linspace(150., 321., 240)
    entire = acoustic_features(x, 16000, pitch)
    clip = acoustic_features(x[60*160:180*160], 16000, pitch[60:180])
    np.testing.assert_array_equal(clip[25:-25], entire[85:155])
    x[:160] = 1
    changed = acoustic_features(x, 16000, pitch)
    np.testing.assert_array_equal(changed[26:], entire[26:])


@pytest.mark.parametrize("n", [1, 3, 127])
def test_silence_and_faint_bleed_remain_quiet_even_in_isolation(n):
    for level, expected in [(0., -2), (1e-7, -2), (.001, -1)]:
        with np.errstate(all="raise"):
            out = acoustic_features(np.full(n * 400, level), 40000, np.zeros(n))
        np.testing.assert_array_equal(out[:, :2], 0)
        np.testing.assert_allclose(out[:, 2], expected, atol=1e-7)


def test_reject_misaligned_or_invalid_inputs():
    x, f0 = np.zeros(320), np.ones(2)
    for wave, sr, pitch in [
        (x, 8000, f0), (x[:-1], 16000, f0), (x, 16000, f0[:-1]),
        (x[:, None], 16000, f0), (x, 16000, f0[:, None]), (x[:0], 16000, f0[:0]),
        (x + np.nan, 16000, f0), (x, 16000, f0 * np.inf), (x, 16000, -f0),
    ]:
        with pytest.raises(ValueError):
            acoustic_features(wave, sr, pitch)
