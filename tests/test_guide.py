"""Independent guide/backing inputs, including alignment and stem fidelity."""
import json

import numpy as np
import pytest
import soundfile as sf

from assets import digest
from cover import audio, ensemble, full_separation, voice
from sing import args_for, run


def test_guide_requires_distinct_files_and_no_separation_options(tmp_path):
    guide, backing = tmp_path / "导唱.wav", tmp_path / "伴奏.wav"
    guide.touch()
    args = [str(guide), "--backing"]
    with pytest.raises(SystemExit):
        args_for([*args, str(backing)])
    with pytest.raises(SystemExit):
        args_for([*args, str(guide)])
    backing.touch()
    for conflict in (["--lead"], ["--instrumental", "0", "1"], ["--ai-harmony"]):
        with pytest.raises(SystemExit):
            args_for([*args, str(backing), *conflict])
    assert args_for([*args, str(backing)]).quality == "guide"


@pytest.mark.parametrize("delta", [-4411, -4410, 0, 4410, 4411])
def test_alignment_only_changes_guide_tail(monkeypatch, delta):
    rng = np.random.default_rng(2)
    backing = rng.random((audio.SR * 2, 2), dtype="f")
    guide = rng.random((len(backing) + delta, 2), dtype="f")
    monkeypatch.setattr(audio, "decode", lambda path, *_: path)
    if abs(delta) > audio.SR // 10:
        with pytest.raises(ValueError, match="100 毫秒"):
            audio.decode_guide(guide, backing, 0, None)
        return
    vocal, music = audio.decode_guide(guide, backing, 0, None)
    assert len(vocal) == len(music) == len(backing)
    np.testing.assert_array_equal(music, backing)
    np.testing.assert_array_equal(vocal[:len(guide)], guide[:len(backing)])
    assert not vocal[len(guide):].any()


def test_guide_render_skips_separation_and_preserves_decoded_backing(tmp_path, monkeypatch):
    guide, backing = tmp_path / "导唱.wav", tmp_path / "独立伴奏.wav"
    t = np.arange(audio.SR * 2) / audio.SR
    v = np.sin(2 * np.pi * 160 * t) * .25
    vocals = np.column_stack((v, v)).astype("f")
    music = np.random.default_rng(3).normal(0, .045, vocals.shape).astype("f")
    audio.save(guide, vocals)
    audio.save(backing, music)

    def forbidden(*_, **kwargs):
        pytest.fail("independent stems must bypass separation and masking")

    def analyze(lead, device, pitch):
        hz = np.full(round(len(lead)*100/audio.SR), 160.)
        plan = voice.pitch_plan(hz, np.ones_like(hz), pitch)
        return lead[:, 0], hz, None, plan

    def no_plugins(*_):
        raise RuntimeError("no external plugins in guide test")

    monkeypatch.setattr(full_separation, "extract", forbidden)
    monkeypatch.setattr(audio, "preserve_instrumentals", forbidden)
    monkeypatch.setattr("sing.local_voice", lambda *_: (guide, backing))
    monkeypatch.setattr("sing.architecture_preset", lambda *_: {"id": "harmonic"})
    monkeypatch.setattr(ensemble, "ROOT", tmp_path)
    monkeypatch.setattr(ensemble.p, "plugin_inserts", no_plugins)
    monkeypatch.setattr(voice, "analyze", analyze)
    sentinel = object()
    monkeypatch.setattr("cover.silk.load_voice", lambda *args: sentinel)
    def convert(x, *args, loaded):
        assert loaded is sentinel
        return x.copy()
    monkeypatch.setattr(voice, "convert", convert)
    monkeypatch.setattr(voice, "clean", lambda: None)
    args = args_for([str(guide), "--backing", str(backing), "--device", "cpu", "--voice", "harmonic",
                     "--mix-mode", "ensemble", "--compress",
                     "--start", ".25", "--duration", "1.25", "--pitch", "0",
                     "--output", str(tmp_path)])
    folder = run(args).parent
    report = json.loads((folder / "处理记录.json").read_text("utf8"))
    assert report["quality"] == "guide" and report["separators"] == []
    assert (report["mix_mode"], report["backing_mode"]) == ("ensemble", "parts")
    assert report["dual_compress"] and report["production"]["ensemble"]["final_bus"]
    assert not report["ai_harmony"] and not (folder/"09_AI和声.wav").exists()
    assert report["backing_input"] == backing.name
    assert report["backing_sha256"] == digest(backing)
    assert report["input_sha256"] == digest(guide)
    assert report["backing_semitones"] == 0
    region = slice(audio.SR // 4, audio.SR * 3 // 2)
    assert report["original_lufs"] == round(audio.loudness(vocals[region]+music[region]), 2)
    for name, expected in (("01_原人声.wav", vocals), ("02_原伴奏.wav", music)):
        stem, sr = sf.read(folder / name, dtype="float32")
        assert sr == audio.SR
        np.testing.assert_array_equal(stem, expected[region])
