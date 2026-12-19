"""CPU-only checks: no model downloads and no real GPU calls."""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from assets import digest
from cover import audio, full_separation as sep


@pytest.fixture
def stems(monkeypatch, tmp_path):
    path = tmp_path / "song.wav"
    path.write_bytes(b"original")
    x = np.random.default_rng(123).normal(0, .2, size=(6*audio.SR+102, 2)).astype("f")
    monkeypatch.setattr(audio, "decode", lambda p, start, duration: x.copy())
    monkeypatch.setattr(sep, "HOME", tmp_path/"cache")
    calls, percentages = [], []

    def seven(song, device, update):
        calls.append("seven")
        update(.4, "seven")
        return song * np.float32(.75)

    def extra(y, stage, device, update):
        calls.append(stage)
        update(1, 2)
        return y * np.float32(.5 if stage == sep.post.LEAD else .25)

    monkeypatch.setattr(sep, "_seven", seven)
    monkeypatch.setattr(sep.post, "separate_stage", extra)

    def get(lead=True, dereverb=True, start=0, duration=None, cache=True):
        percentages.clear()
        result = sep.extract(path, start, duration, lead, "cpu",
                             lambda p, label: percentages.append(p), dereverb=dereverb, cache=cache)
        assert percentages == sorted(percentages) and percentages[-1] == 51
        return result
    return get, x, calls, path


def test_stages_independent_and_reusable(stems):
    get, x, calls, path = stems
    song, vox, wet, dry, stats = get(False, False)
    assert calls == ["seven"] and dry is wet is vox and not stats["hit"]
    assert stats["source"] == digest(path)
    np.testing.assert_array_equal(song, x)
    np.testing.assert_array_equal(vox, x * .75)
    vox[:] = 0
    _, vox, wet, dry, stats = get()
    assert calls == ["seven", sep.post.LEAD, sep.post.DRY]
    assert stats["reused"] == 1 and stats["computed"] == 2
    np.testing.assert_array_equal(vox, x * .75)
    np.testing.assert_array_equal(wet, vox * .5)
    np.testing.assert_array_equal(dry, wet * .25)
    assert get(True, False)[-1]["hit"]
    # With a short song both the full song and the preview span all input.
    clip = get(start=1.2, duration=2.3)
    assert clip[-1]["hit"] and len(calls) == 3
    np.testing.assert_array_equal(clip[3], dry[52920:154350])
    _, v2, w2, d2, stats = get(False, True)
    assert w2 is v2 and stats["computed"] == 1 and calls[-1] == sep.post.DRY
    np.testing.assert_array_equal(d2, v2 * .25)
    assert len({sep.recipe(a, b, dev) for a in (True, False) for b in (True, False)
                for dev in ("cpu", "cuda")}) == 8
    assert len(sep.separators(True, True)) == 9 and len(sep.separators(False, False)) == 7


def test_cache_tamper_and_input_invalidation(stems):
    get, _, calls, path = stems
    stats = get()[-1]
    record, = (d for d in sep.HOME.rglob("记录.json") if d.parent.name == stats["recipe"])
    info = json.loads(record.read_text("utf8"))
    info["sha256"] = "invalid"
    record.write_text(json.dumps(info), "utf8")
    calls.clear()
    assert get()[-1]["computed"] == 1 and calls == [sep.post.DRY]
    assert get()[-1]["hit"]
    path.write_bytes(b"updated")
    assert get()[-1]["computed"] == 3
    assert get(cache=False)[-1]["computed"] == 3


def test_context_real_crop_and_clamp(stems, monkeypatch):
    get, _, _, _ = stems
    sr = audio.SR
    song = np.arange((60*sr + 133)*2, dtype="f").reshape(-1, 2)
    monkeypatch.setattr(audio, "decode", lambda *_: song)
    seen = []

    def seven(x, device, update):
        seen.append((len(x), x[0, 0], x[-1, 1]))
        return x.copy()

    monkeypatch.setattr(sep, "_seven", seven)
    for start, duration, left, right in ((1, 2, 0, 27*sr), (28, 4, 4*sr, 56*sr),
                                          (52, 12, 28*sr, len(song))):
        orig, vox, wet, dry, stats = get(False, False, start, duration, cache=False)
        assert seen[-1] == (right-left, song[left, 0], song[right-1, 1])
        assert stats["context_frames"] == [left, right] and wet is dry is vox
        np.testing.assert_array_equal(vox, song[start*sr:(start+duration)*sr])
        np.testing.assert_array_equal(orig, vox)
    assert not sep.HOME.exists()
    for start, duration in ((-1, 1), (60, 2), (4, .99)):
        with pytest.raises(ValueError):
            get(start=start, duration=duration)


@pytest.mark.parametrize("frames", [512*64, 512*64+1, 512*64-7, 44100+73])
def test_streaming_blend_matches_original_ugamii(monkeypatch, frames):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ref = importlib.util.spec_from_file_location("ug7_reference", sep.fetch.UPSTREAM / "ensemble.py")
    ug = importlib.util.module_from_spec(ref)
    ref.loader.exec_module(ug)
    weights = ug.get_ensemble_weights()
    rng = np.random.default_rng(31)
    stems = [rng.normal(0, .25, (frames, 2)).astype("f") for _ in weights]
    # Reference is the original whole-signal, seven-spectrogram stack.
    stfts = np.stack([ug.stft_stereo(x, audio.SR) for x in stems])
    reference = ug.istft_stereo(np.sum(stfts * weights[:, None, :, None], axis=0), audio.SR, frames)
    actual = sep._blend(iter(stems), weights, frames, "cpu", block=16)
    np.testing.assert_allclose(actual, reference, atol=3e-7, rtol=1e-6)


def test_invalid_outputs_are_not_cached(stems, monkeypatch):
    get, _, _, _ = stems
    monkeypatch.setattr(sep, "_seven", lambda x, *a: np.full_like(x, np.nan))
    with pytest.raises(ValueError):
        get()
    assert not list(sep.HOME.rglob("人声.wav"))


def test_worker_watchdog_allows_torch_startup_and_reaps_orphans():
    # Blocking read(0) on Windows can hold the CRT descriptor lock while
    # Torch or a child-process probe inspects stdin during initialization.
    code = ("import os, threading, time; from cover.full_separation import _watch_parent; "
            "threading.Thread(target=_watch_parent, daemon=True).start(); ")
    for workload, close, status in (("time.sleep(.1); os.isatty(0); import torch", False, 0),
                                    ("time.sleep(60)", True, 1)):
        with subprocess.Popen([sys.executable, "-c", code + workload], cwd=sep.ROOT,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
                              stdin=subprocess.PIPE,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as p:
            try:
                if close:
                    p.stdin.close()
                assert p.wait(timeout=20) == status
            finally:
                if p.poll() is None:
                    p.terminate()


def test_thermal_guard_restored_after_failure(monkeypatch):
    monkeypatch.delenv("RVC_THERMAL_GUARD", raising=False)
    with pytest.raises(RuntimeError), sep._thermal_guard("cuda"):
        assert os.getenv("RVC_THERMAL_GUARD") == "1"
        raise RuntimeError("interrupted")
    assert "RVC_THERMAL_GUARD" not in os.environ
    monkeypatch.setenv("RVC_THERMAL_GUARD", "0")
    with sep._thermal_guard("cuda"):
        assert os.getenv("RVC_THERMAL_GUARD") == "0"


def test_available_never_fetches_models(monkeypatch, tmp_path):
    monkeypatch.setattr(sep.fetch, "CHECKPOINTS", tmp_path)
    assert not sep.available(False, False)
    assert not any(tmp_path.iterdir())


def test_training_solo_window_exports_dry_guide(monkeypatch, tmp_path):
    import soundfile as sf
    from training import solo_windows as solo
    name = "sample"
    track = tmp_path / f"{name}.m4a"
    track.write_bytes(b"test")
    meta = dict(title="燈", uploader="MyGO_AveMujica", sha256=digest(track), url="local")
    track.with_suffix(".json").write_text(json.dumps(meta), "utf8")
    out = tmp_path/"stems"
    out.mkdir()
    monkeypatch.setattr(solo, "HOME", tmp_path)
    monkeypatch.setattr(solo, "DEST", out)
    monkeypatch.setattr(solo, "yield_to_studio", lambda: None)
    monkeypatch.setattr(solo, "pause_if_hot", lambda **kw: None)
    guide = np.full((audio.SR, 2), .1, dtype="f")

    def extract(path, start, length, lead, device, progress, *, dereverb):
        assert path == track and (start, length) == (8, 1) and lead and dereverb
        return guide*4, guide*3, guide*2, guide, dict(source=meta["sha256"], computed=3)

    monkeypatch.setattr(sep, "extract", extract)
    solo.extract(name, 8, 9)
    np.testing.assert_array_equal(sf.read(out/"sample_008_009.wav", dtype="float32")[0], guide)


def test_mandarin_keeps_harmony_without_returning_reverb(monkeypatch, tmp_path):
    from training import mandarin as m
    monkeypatch.setattr(m, "WINDOW", 1)
    monkeypatch.setattr(m, "path_for", lambda *args: tmp_path/"source.wav")
    monkeypatch.setattr(m, "yield_to_studio", lambda: None)
    monkeypatch.setattr(m, "pause_if_hot", lambda **kw: None)
    monkeypatch.setattr(m, "match_loudness", lambda mixes: -16.)
    session = m.Session(bundle=({"test": None}, {}), out=tmp_path, state=tmp_path/"state.json")
    song, vocals, main, dry = [np.full((audio.SR, 2), v, dtype="f") for v in (.9, .7, .5, .3)]

    def extract(path, start, duration, lead, device, progress, *, dereverb):
        assert lead and dereverb
        progress(51, "done")
        return song, vocals, main, dry, dict(source="hash", hit=True)

    def convert(guide, backing, step, keys):
        np.testing.assert_array_equal(guide, dry)
        np.testing.assert_array_equal(backing, song-main)
        return [dry.copy()], {}, {}

    monkeypatch.setattr(sep, "extract", extract)
    monkeypatch.setattr(session, "convert", convert)
    item = dict(sha256="hash", title="test", artist="test", vocal="女", url="local", focus="test")
    assert session.render(item, [{"start": 1}], 1)["separation"]["hit"]
