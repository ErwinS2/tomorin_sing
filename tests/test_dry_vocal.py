"""Exercise the public dry-vocal CLI without downloading or loading weights."""
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

import dry_vocal


@pytest.mark.parametrize("entry", [["dry_vocal.py"], ["-m", "training.blend15_convert"]])
def test_help(entry):
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", *entry, "--help"],
        cwd=Path(dry_vocal.__file__).parent, capture_output=True, encoding="utf8", check=True)
    assert "自适应气声" in result.stdout and "基础气声" in result.stdout
    assert not re.search(r"\b[GXW]\b|blend15|air14", result.stdout)


@pytest.mark.parametrize("options, mode, shift", [
    ([], "adaptive", 7),
    (["--voice", "adaptive", "--shift", "0"], "adaptive", 0),
    (["--voice", "airflow", "--shift", "-2"], "airflow", -2),
])
def test_dry_vocal(tmp_path, monkeypatch, capsys, options, mode, shift):
    import torch
    from training import air14_convert
    from cover import v1_infer, voice, voice_body

    # Keep the parent test runner's Torch environment unchanged.
    for key in ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        monkeypatch.setenv(key, os.getenv(key, ""))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: None)

    source, output = tmp_path / "清唱.wav", tmp_path / "成品.flac"
    source.touch()
    guide = np.full((44100, 2), .25, dtype="f")

    def read(path, start, duration):
        assert (path, start, duration) == (source, 1.5, 1.)
        return guide

    def analyze(audio, device, semitones):
        assert audio is guide and semitones == shift and device == "cpu"
        return None, None, [0, 1], dict(rvc_semitones=shift, vocal_post_semitones=0)

    def synth(key, x, pitch, cuts, plan, device, rate, audio, progress):
        assert key == {"adaptive": v1_infer.ADAPTIVE, "airflow": v1_infer.AIRFLOW}[mode]
        assert rate == .52 and plan["synthesis_seed"] == 2026
        progress(1, 1)
        return audio[:, 0]

    monkeypatch.setattr(air14_convert, "read_vocal", read)
    monkeypatch.setattr(v1_infer, "resolve", lambda *a, **kw: None)
    monkeypatch.setattr(v1_infer, "synthesize", synth)
    monkeypatch.setattr(voice, "analyze", analyze)
    monkeypatch.setattr(voice_body, "lift_voice", lambda audio, *a, **kw: audio)
    dry_vocal.main([str(source), str(output), "--start", "1.5", "--duration", "1", *options])
    info = sf.info(output)
    assert (info.frames, info.channels, info.samplerate, info.subtype) == (44100, 1, 44100, "PCM_24")
    log = capsys.readouterr().out
    assert dry_vocal.VOICES[mode] in log and f"{shift:+d} 半音" in log
    assert f"{dry_vocal.VOICES[mode]} 干声分块 1/1" in log


def test_reject_overwrite(tmp_path, capsys):
    existing = tmp_path / "人声.wav"
    existing.write_bytes(b"keep")
    with pytest.raises(SystemExit) as stop:
        dry_vocal.main([str(existing), str(existing)])
    assert stop.value.code == 2 and "拒绝覆盖" in capsys.readouterr().err
    assert existing.read_bytes() == b"keep"


@pytest.mark.parametrize("error", [KeyError("index"), FileNotFoundError("asset")])
def test_model_errors_use_public_terms(error):
    message = dry_vocal._model_error(error)
    assert "歌声生成器" in message and "voicepack.py" in message
