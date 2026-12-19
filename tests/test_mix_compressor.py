import shutil
from subprocess import CompletedProcess

import numpy as np
import pytest

from cover import audio, mix_compressor


def voice():
    # Odd sample count catches accidental stereo interleaving or tail trimming.
    t = np.arange(audio.SR * 4 + 1) / audio.SR
    level = np.where(t < .2, 0, np.where(t < 2, .04, .42))
    return (np.sin(2 * np.pi * 330 * t) * level).astype("f")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_compress_vocal_preserves_time_pitch_and_loudness():
    dry = voice()
    original = dry.copy()
    report = {}
    wet = mix_compressor.compress_vocal(dry, report=report)
    assert np.array_equal(dry, original)
    assert wet.shape == dry.shape and wet.dtype == np.float32
    assert np.array_equal(np.sign(wet), np.sign(dry))
    assert audio.loudness(wet) == pytest.approx(audio.loudness(dry), abs=.03)
    assert report["ratio"] == 2 and report["detection"] == "rms"
    assert report["makeup_db"] > 0
    assert np.argmax(abs(np.fft.rfft(wet[3*audio.SR:-1]))) == 330
    gain = [np.linalg.norm(y) / np.linalg.norm(x) for x, y in (
        (dry[audio.SR:2*audio.SR], wet[audio.SR:2*audio.SR]),
        (dry[3*audio.SR:], wet[3*audio.SR:]))]
    assert gain[0] > gain[1] * 1.1
    quieter = mix_compressor.compress_vocal(dry * .25)
    assert np.allclose(quieter, wet * .25, atol=2e-5)


def test_short_and_silent_audio_bypass_without_invoking_ffmpeg(monkeypatch):
    monkeypatch.setattr(mix_compressor, "_compress", lambda *_: pytest.fail("unexpected FFmpeg call"))
    for dry in (np.zeros(audio.SR, "f"), np.ones(440, "f")):
        assert np.array_equal(mix_compressor.compress_vocal(dry), dry)
    for data in ([], [0, np.nan], [0, np.inf], np.zeros((audio.SR, 2))):
        with pytest.raises(ValueError):
            mix_compressor.compress_vocal(data)


@pytest.mark.parametrize("failure", ["missing", "failed", "truncated", "nonfinite", "silent"])
def test_invalid_render_cannot_enter_the_mix(monkeypatch, failure):
    dry = voice()
    payload = np.full_like(dry, np.nan if failure == "nonfinite" else 0).tobytes()
    response = CompletedProcess([], int(failure == "failed"),
                                payload[:-4] if failure == "truncated" else payload, b"codec")
    monkeypatch.setattr(shutil, "which", lambda _: None if failure == "missing" else "ffmpeg")
    monkeypatch.setattr(mix_compressor.subprocess, "run", lambda *a, **kw: response)
    with pytest.raises(RuntimeError):
        mix_compressor.compress_vocal(dry)
