import json
import os
from unittest.mock import Mock

import numpy as np
import pytest

import assets
import ddsp_pack
from cover import audio, formant, voice, v1_infer
from cover.storage import share_stems, same_stem, STEMS
from gui import Studio, command
from sing import args_for, run
from cover.pitch import note_metrics as high_notes


def test_high_notes_keep_unvoiced_frames_in_denominator():
    source = np.array([200, 400, 400, 400, 400, 400, 400.])
    converted = np.array([400, 800, 800, 0, 0, 400, 800.])
    envelope = np.array([1, 1, 1, 1, 1, 1, 0.])
    stats = high_notes(source, converted, envelope, 12)
    assert stats == {"source_threshold_hz": 392, "source_seconds": .05,
                     "detected_pct": 60., "within_50_cents_pct": 40.,
                     "longest_undetected_ms": 20}
    assert high_notes(source, converted, envelope, 12, 450)["detected_pct"] is None


def test_missing_presets_are_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    monkeypatch.setattr(assets, "download", lambda *_: pytest.fail("unexpected download"))
    for preset in ("harmonic", "silk", "archPitch", "selected", "stage06"):
        with pytest.raises(ValueError, match="缺少"):
            assets.local_voice(preset)


def test_octave():
    for hz in (145, 275, 510):
        plan = voice.pitch_plan(np.full(90, hz), np.ones(90), "octave")
        assert plan["voice_semitones"] == 12 and plan["backing_semitones"] == 0
        assert plan["rvc_semitones"] + plan["vocal_post_semitones"] == 12
        assert bool(plan["vocal_post_semitones"]) == (hz == 510)
        assert plan["output_hz_p10_median_p90_estimate"][1] == hz * 2


@pytest.mark.parametrize("request_key,first,second", [("octave9", 9, 3), ("12", 12, 0), ("post12", 0, 12)])
def test_fixed_octave_options(tmp_path, request_key, first, second):
    path = tmp_path/"歌.wav"
    path.touch()
    args = args_for(command(str(path), "full", request_key, 0, .52, False)[3:])
    for hz in (165, 435):
        plan = voice.pitch_plan(np.full(90, hz), np.ones(90), args.pitch)
        assert (plan["rvc_semitones"], plan["vocal_post_semitones"]) == (first, second)
        assert plan["backing_semitones"] == 0 and plan["voice_semitones"] == 12


def test_solo_post_transpose():
    x = np.sin(2*np.pi*300*np.arange(3*audio.SR)/audio.SR).astype("f")
    y = audio.shift_solo(x, 9)
    assert x.shape == y.shape
    hz = np.argmax(np.abs(np.fft.rfft(y[audio.SR:2*audio.SR])))
    assert abs(hz - 300 * 2**.75) <= 1


def test_desktop_to_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(v1_infer, "ROOT", tmp_path)
    monkeypatch.setattr(ddsp_pack, "HOME", tmp_path / "models/ddsp-v2")
    song = tmp_path / "我的歌.wav"
    music = tmp_path / "伴奏.wav"
    song.touch()
    music.touch()
    def parse(**kwargs):
        return args_for(command(str(song), "full", "octave", -.5, .52, False,
                                ("15", "20"), room=.1, **kwargs)[3:])
    args = parse(sections="0-4.5，8-9")
    assert args.instrumental == [[0, 4.5], [8, 9]]
    assert args.pitch == "octave" and args.room == .1 and args.index_rate == .52
    assert args.voice == "stage06" and args.fullness == "natural"
    assert args.mix_mode == "ensemble"
    assert args.backing_mode == "parts"
    archived = parse(voice="harmonic")
    assert (archived.backing_mode, archived.mix_mode) == ("parts", "ensemble")
    assert parse(voice="selected").voice == "selected"
    assert args_for([str(song)]).formant == parse().formant == 0
    for step in (-3, -.1, 1.2, 3):
        assert parse(formant=step).formant == step
    for bad in (-3.1, 3.01, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="共振峰"):
            parse(formant=bad)
        with pytest.raises(SystemExit):
            args_for([str(song), "--formant", str(bad)])
    with pytest.raises(SystemExit):
        args_for([str(song), "--voice", "selected", "--model", str(song)])
    guide = parse(backing=str(music), sections="1-2")
    assert guide.quality == "guide" and not guide.instrumental
    for invalid in ("1-0", "ab", "0-NaN", "1-2-3"):
        with pytest.raises(ValueError):
            parse(sections=invalid)
    with pytest.raises(ValueError):
        parse(backing=str(song))


@pytest.mark.parametrize("step", [0, -1.2])
def test_experiment_render_and_restore(tmp_path, monkeypatch, step):
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    preset = "selected"
    model = tmp_path / "训练记录" / assets.LOCAL_MODELS[preset]
    index = model.with_name("voice.index")
    model.parent.mkdir(parents=True)
    for path in (model, index):
        path.write_bytes(path.name.encode())
    root = model.parent.parent
    (root / "状态.json").write_text(json.dumps(dict(best=20, best_sha=assets.digest(model))), "utf8")
    (root / "评估-20.json").write_text(json.dumps(dict(model_sha256=assets.digest(model),
                                                        index_sha256=assets.digest(index))), "utf8")
    song, backing = tmp_path / "导唱.wav", tmp_path / "伴奏.wav"
    song.touch()
    backing.touch()
    from cover import ensemble
    cli = command(str(song), "full", "0", 0, .52, False, backing=str(backing), voice=preset,
                  formant=step, backing_mode="classic")
    args = args_for(cli[3:] + ["--device", "cpu", "--independent-stems", "--output", str(tmp_path)])
    tone = (.1 * np.sin(2*np.pi*330*np.arange(audio.SR)/audio.SR)).astype("f")
    stereo = np.column_stack([tone, tone])
    plan = voice.pitch_plan(np.full(100, 330), np.ones(100), 0)
    plan["index_rate"] = .52
    monkeypatch.setattr(audio, "decode_guide", lambda *_: (stereo, np.zeros_like(stereo)))
    monkeypatch.setattr(voice, "analyze", lambda *_: (None, None, [], plan))
    monkeypatch.setattr(voice, "clean", lambda: None)
    convert = Mock(return_value=tone)
    monkeypatch.setattr(voice, "convert", convert)
    shift = Mock(return_value=tone * .8)
    ride = Mock(wraps=audio.ride_voice)
    monkeypatch.setattr(formant, "shift_formants", shift)
    monkeypatch.setattr(audio, "ride_voice", ride)
    render = Mock(return_value=(stereo, stereo, tone, np.zeros_like(stereo),
                                dict(production=dict(plugins=[], fallbacks=[]))))
    monkeypatch.setattr(ensemble, "render", render)
    result = run(args)
    render.assert_called_once()
    assert convert.call_args.args[-2:] == (model, index)
    if step:
        shift.assert_called_once_with(tone, step, audio.SR)
        assert ride.call_args.args[1] is shift.return_value
    else:
        shift.assert_not_called()
    assert result.name.startswith("成品_高松灯_")
    report = json.loads((result.parent / "处理记录.json").read_text("utf8"))
    assert report["voice_preset"] == preset
    assert (report["backing_mode"], report["mix_mode"]) == ("classic", "ensemble")
    assert report["formant_semitones"] == step
    assert report["model_sha256"] == assets.digest(model)
    assert report["index_sha256"] == assets.digest(index)
    app = Mock(process=None, selected=result.parent, takes={result.parent: report})
    app.song.get.return_value = str(song)
    Studio.apply_settings(app)
    app.voice.set.assert_called_once_with(preset)
    app.formant_steps.set.assert_called_once_with(round(step*10))
    del report["formant_semitones"]
    Studio.apply_settings(app)
    app.formant_steps.set.assert_called_with(0)


def test_desktop_separation_and_fullness(tmp_path, monkeypatch):
    monkeypatch.setattr(v1_infer, "ROOT", tmp_path)
    monkeypatch.setattr(ddsp_pack, "HOME", tmp_path / "models/ddsp-v2")
    song, backing = tmp_path / "人声.wav", tmp_path / "伴奏.wav"
    song.touch()
    backing.touch()

    def parse(quality, *, lead=False, rate=.52, **opts):
        return args_for(command(str(song), quality, "5", 0, rate, lead, room=0, **opts)[3:])

    full = parse("full")
    assert (full.quality, full.lead, full.dereverb, full.room) == ("full", True, True, 0)
    assert full.voice == "stage06" and full.fullness == "natural"
    for lead in (False, True):
        for dry in (False, True):
            seven = parse("seven", lead=lead, dereverb=dry)
            assert (seven.quality, seven.lead, seven.dereverb) == ("seven", lead, dry)
    for mode in ("base", "dynamics", "source", "both"):
        args = parse("full", voice="archPitch", fullness=mode)
        assert args.fullness == mode and args.index_rate == .52
    assert parse("full", voice="harmonic").fullness == "natural"
    for mode in ("natural", "clean", "smooth"):
        args = parse("seven", voice="harmonic", fullness=mode)
        assert (args.voice, args.fullness, args.index_rate) == ("harmonic", mode, .52)
    silk = parse("full", voice="silk")
    assert (silk.voice, silk.fullness, silk.index_rate) == ("silk", "natural", .52)
    for preset in ("harmonic", "silk", "archPitch", "stage06"):
        with pytest.raises(ValueError, match="52%"):
            parse("seven", voice=preset, rate=.62)
    for preset, mode in (("archPitch", "rich"), ("harmonic", "base"), ("harmonic", "both"),
                         ("harmonic", "rich"), ("silk", "clean"), ("silk", "smooth"), ("silk", "rich"),
                         ("stage06", "base"), ("stage06", "smooth")):
        with pytest.raises(ValueError, match="声音方案"):
            parse("full", voice=preset, fullness=mode)
    with pytest.raises(ValueError, match="连续音高"):
        parse("full", fullness="source", voice="selected")
    for retired in ("ensemble", "quick", "studio"):
        with pytest.raises(ValueError, match="完整流程"):
            parse(retired)
    guide = parse("full", backing=str(backing), lead=True, dereverb=True)
    assert guide.quality == "guide" and not (guide.lead or guide.dereverb)


def test_desktop_stage06_has_one_mode_and_no_legacy_phrasing(tmp_path):
    song = tmp_path / "song.wav"
    song.touch()
    argv = command(str(song), "full", 5, 0, .52, False, voice="stage06")
    assert argv[argv.index("--voice")+1] == "stage06"
    assert argv[argv.index("--index-rate")+1] == "0.52"
    assert argv[argv.index("--fullness")+1] == "natural"
    assert argv.count("--backing-mode") == argv.count("--mix-mode") == 1
    assert "--phrasing" not in argv
    assert not args_for(argv[3:]).phrasing
    assert args_for(argv[3:]).mix_mode == "ensemble"
    assert args_for(argv[3:]).backing_mode == "parts"
    assert args_for(argv[3:]+["--backing-mode","smart"]).backing_mode == "smart"


@pytest.mark.parametrize("preset,backing_mode,pitch,requested_engine", [
    ("stage06","parts",0,None), ("stage06","parts",5,None),
    ("stage06","smart",5,None), ("stage06","classic",5,None),
    ("stage14","parts",7,None), ("stage15","parts",7,None), ("stage20","parts",7,None),
    *(("stage15", "parts", step, engine) for engine in ("base", "e3", "r3f")
      for step in (-12, -11, -7, 0, 7, 11, 12)),
])
def test_render_routes_original_lead_to_ensemble(tmp_path, monkeypatch, preset, backing_mode, pitch, requested_engine):
    import soundfile as sf
    import sing
    from cover import backing, ensemble, music17, stage06_infer

    song = tmp_path / "song.wav"
    song.touch()
    t = np.arange(audio.SR) / audio.SR
    dry = (.13 * np.sin(2*np.pi*250*t)).astype("f")
    guide = np.column_stack((dry, dry))
    lead = .8 * guide
    vocals = .9 * guide
    music = np.full_like(guide, .05)
    recording = lead + music
    hz = np.full(100, 250.)
    plan = voice.pitch_plan(hz, np.ones(100), pitch)
    monkeypatch.setattr(sing, "local_voice", lambda *_: (song, song))
    monkeypatch.setattr(sing, "architecture_preset", lambda *_: {"id": "E"})
    monkeypatch.setattr(sing, "prepare_stems", lambda *_: (recording, vocals, lead, guide, {}, []))
    monkeypatch.setattr(voice, "analyze", lambda *_: (None, hz, [], plan))
    monkeypatch.setattr(voice, "clean", lambda: None)
    monkeypatch.setattr(stage06_infer, "bundle", lambda *_: None)
    monkeypatch.setattr(stage06_infer, "synthesize", lambda *a, **kw: dry)
    monkeypatch.setattr(v1_infer, "resolve", lambda key: (song, song, {"id":key}))
    synth = Mock(return_value=dry)
    monkeypatch.setattr(v1_infer, "synthesize", synth)
    inserts = dict(plugins=["mock"], fallbacks=[], compressor={"enabled": True})
    result = (music + guide, guide, dry, music, dict(production=inserts, mix_gain_db=0))
    render = Mock(return_value=result)
    monkeypatch.setattr(ensemble, "render", render)
    expected_engine = (requested_engine or "base") if backing_mode == "parts" else None
    expected_backing = 0 if abs(pitch) == 12 else pitch
    def shift(src, steps, *, mode, device, report, progress, engine=None):
        np.testing.assert_allclose(src, music, atol=1e-7)
        assert steps == expected_backing and mode == backing_mode and device == "cpu"
        assert engine == expected_engine
        report.update(mode=mode, engine="bypass" if not steps else "mock", fallbacks=[])
        if steps:
            progress(1,1)
        return src*2 if steps else src
    parts, smart = Mock(side_effect=shift), Mock(side_effect=shift)
    monkeypatch.setattr(music17,"transpose",parts)
    monkeypatch.setattr(backing,"transpose",smart)
    cli = command(str(song), "full", pitch, 0, .52, True, voice=preset,
                  backing_mode=backing_mode, pitch_engine=requested_engine, compress=True)
    args = args_for(cli[3:] + ["--device", "cpu", "--independent-stems", "--output", str(tmp_path)])
    folder = run(args).parent
    if preset == "stage06":
        synth.assert_not_called()
    else:
        synth.assert_called_once()
        values = synth.call_args.args
        assert values[0] == preset and values[4]["architecture"] == {"id":preset}
        assert values[4]["rvc_semitones"] == pitch and values[4]["vocal_post_semitones"] == 0
        assert values[4]["synthesis_seed"] == 2026 and values[5:7] == ("cpu", .52)
        assert values[7] is guide and callable(values[8])
    assert (parts.call_count,smart.call_count)==((1,0) if backing_mode=="parts" else (0,1))
    render.assert_called_once()
    values, options = render.call_args
    assert values[0] is recording and values[2] is dry and values[3] is guide
    assert values[5] == pitch
    np.testing.assert_allclose(values[1], music*2 if expected_backing else music, atol=1e-7)
    assert options["original_lead"] is lead and options["compress"] is True
    assert options["harmony"] is None and options["stems"] is None
    report = json.loads((folder/"处理记录.json").read_text("utf8"))
    assert (report["voice_preset"], report["mix_mode"]) == (preset, "ensemble")
    assert report["backing_mode"] == report["backing_processing"]["mode"] == backing_mode
    assert report["pitch_engine"] == expected_engine
    assert report["requested_pitch"] == report["voice_semitones"] == pitch
    assert report["backing_semitones"] == expected_backing
    assert report["backing_processing"]["engine"] == ("mock" if expected_backing else "bypass")
    assert report["production"] == inserts
    assert report["compressor"] == inserts["compressor"]
    np.testing.assert_array_equal(sf.read(folder/"07_混音用伴奏.wav")[0], music)


@pytest.mark.parametrize("pitch,literal,main,band,chorus,post", [
    (12, False, 12, 0, 0, 0),
    (7, False, 7, 7, 7, 0),
    (-12, False, -12, 0, -12, 0),
    ("auto", False, 12, 0, 12, 0),
    ("post12", False, 12, 0, 12, 12),
    (12, True, 12, 12, 12, 0),
])
def test_ai_harmony_pitch_routing(tmp_path, monkeypatch, pitch, literal, main, band, chorus, post):
    import sing
    from cover import ensemble, harmony, music17

    song = tmp_path / "song.wav"
    song.touch()
    cli = command(str(song), "full", pitch, 0, .52, True, voice="stage15", ai_harmony=True)
    if literal:
        cli.append("--literal-backing")
    args = args_for(cli[3:] + ["--device", "cpu", "--independent-stems", "--output", str(tmp_path)])
    t = np.arange(audio.SR) / audio.SR
    lead = np.column_stack([.2 * np.sin(2*np.pi*130*t)]*2).astype("f")
    vocals = lead + np.column_stack([.1 * np.sin(2*np.pi*195*t)]*2).astype("f")
    monkeypatch.setattr(sing, "prepare_stems", lambda *_: (vocals + .02, vocals, lead, lead, {}, []))
    monkeypatch.setattr(v1_infer, "resolve", lambda *_: (song, song, {"weights": "test"}))
    monkeypatch.setattr(voice, "clean", lambda: None)
    monkeypatch.setattr(audio, "shift_solo", lambda y, steps: y)
    monkeypatch.setattr(audio, "save", Mock())

    def analyze(ref, device, requested):
        # This low lead also selects +12 in auto mode, independently of manual +12.
        hz = np.full(len(ref)//harmony.HOP, 130. if ref is lead else 195.)
        return None, hz, [0, len(hz)], voice.pitch_plan(hz, np.ones_like(hz), requested)

    def synth(preset, x, hz, cuts, plan, device, rate, ref, progress):
        assert plan["rvc_semitones"] == (main if ref is lead else chorus) - post
        plan.update(architecture={"weights": "test"}, index_rate=rate)
        return ref[:, 0].copy()

    def transpose(src, steps, *, report, **kwargs):
        assert steps == band
        report.update(fallbacks=[])
        return src

    def render(song, backing, dry, *args, harmony, stems, **kwargs):
        assert harmony.any()
        stems.update(harmony=harmony, music=backing)
        return song, lead, dry, backing, {"production": {"fallbacks": []}}

    convert = Mock(wraps=harmony.convert)
    monkeypatch.setattr(voice, "analyze", analyze)
    monkeypatch.setattr(v1_infer, "synthesize", synth)
    monkeypatch.setattr(harmony, "convert", convert)
    monkeypatch.setattr(music17, "transpose", transpose)
    monkeypatch.setattr(ensemble, "render", render)
    folder = run(args).parent
    convert.assert_called_once()
    assert (convert.call_args.args[2], convert.call_args.kwargs["post"]) == (chorus, post)
    report = json.loads((folder/"处理记录.json").read_text("utf8"))
    assert (report["voice_semitones"], report["backing_semitones"]) == (main, band)
    assert report["harmony_processing"]["converted"]
    assert report["harmony_processing"]["semitones"] == chorus


@pytest.mark.parametrize("step", range(-12, 13))
def test_desktop_manual_pitch_hint(step):
    app = Mock()
    app.backing_mode.get.return_value = "parts"
    app.pitch.get.return_value = str(step)
    app.ai_harmony.get.return_value = True
    Studio.pitch_hint(app)
    text = app.advice.configure.call_args.kwargs["text"]
    assert f"人声 {step:+d} 半音" in text
    assert ("AI 和声原调" in text) == (step == 12)
    if step in (-12, 0, 12):
        assert "伴奏" in text and "原调" in text
    else:
        assert f"伴奏 {step:+d} 半音" in text
    if step == 12:
        app.ai_harmony.get.return_value = False
        Studio.pitch_hint(app)
        assert "AI 和声" not in app.advice.configure.call_args.kwargs["text"]


@pytest.mark.parametrize("step", [-12, 12])
def test_desktop_reusing_octave_settings_warns_only_if_backing_changes(step):
    info = dict(input="song.wav", voice_preset="selected", requested_pitch=step, voice_semitones=step,
                quality="full", index_rate=.52, room=.08, vocal_gain_db=0, backing_mode="parts",
                mix_mode="ensemble", pitch_engine="e3", backing_semitones=step)
    app = Mock(process=None, selected="take", takes={"take": info})
    app.song.get.return_value = "other.wav"
    Studio.apply_settings(app)
    app.pitch.set.assert_called_with(str(step))
    app.pitch_engine.set.assert_called_with("e3")
    assert f"伴奏从 {step:+d} 半音改为原调" in app.set_progress.call_args.args[1]
    assert info["backing_semitones"] == step
    info["backing_semitones"] = 0
    Studio.apply_settings(app)
    assert "伴奏从" not in app.set_progress.call_args.args[1]


def test_desktop_stage06_appears_only_after_acceptance(tmp_path, monkeypatch):
    import gui
    monkeypatch.setattr(gui, "ROOT", tmp_path)
    monkeypatch.setattr(v1_infer, "ROOT", tmp_path)
    monkeypatch.setattr(ddsp_pack, "HOME", tmp_path / "models/ddsp-v2")
    monkeypatch.setattr(assets, "harmonic_preset", lambda: {})
    monkeypatch.setattr(assets, "silk_preset", lambda: {})
    verify = Mock(side_effect=ValueError("尚未通过验收"))
    monkeypatch.setattr(assets, "stage06_preset", verify)
    app = Mock(voice_buttons={key: Mock() for key in gui.OPTIONAL_VOICES})
    app.model_choices.side_effect = lambda: Studio.model_choices(app)
    app.sync.side_effect = app.model_choices
    app.listing.get_children.return_value = ()
    app.voice.get.return_value = "stage06"
    Studio.refresh(app)
    app.voice_buttons["stage06"].grid_remove.assert_called_once()
    app.voice.set.assert_called_once_with("harmonic")
    verify.side_effect = None
    app.voice.get.return_value = "silk"
    app.voice.set.reset_mock()
    Studio.refresh(app)
    app.voice_buttons["stage06"].grid.assert_called_once()
    app.voice.set.assert_not_called()
    assert app.default_voice == "stage06"
    Studio.refresh(app, initial=True)
    app.voice.set.assert_called_once_with("stage06")
    assert not app.archive_open
    app.voice_buttons["harmonic"].grid_remove.assert_called_once()
    app.voice.get.return_value = "stage06"
    Studio.toggle_archive(app)
    assert app.archive_open
    app.voice_buttons["silk"].grid.assert_called()
    app.voice.get.return_value = "silk"
    Studio.toggle_archive(app)
    assert not app.archive_open
    app.voice.set.assert_called_with("stage06")
    app.voice_buttons["silk"].grid_remove.assert_called()
    Studio.reset(app)
    app.voice.set.assert_called_with("stage06")
    app.fullness.set.assert_called_with("natural")
    app.backing_mode.set.assert_called_with("parts")
    app.mix_mode.set.assert_not_called()
    app.compress.set.assert_called_with(True)
    app.lift.set.assert_called_with(True)
    app.auto_guide.set.assert_called_with(True)
    app.room.set.assert_called_with(16)


def test_desktop_production_options_and_history(tmp_path):
    import gui
    song = tmp_path / "mix.wav"
    song.touch()
    for backing in ("parts", "smart", "classic"):
        argv = command(str(song), "full", 5, 0, .52, False, voice="stage06",
                       backing_mode=backing, compress=True, lift=True, auto_guide=True)
        assert argv.count("--lift") == argv.count("--auto-guide") == 1
        assert argv[argv.index("--backing-mode")+1] == backing
        assert argv[argv.index("--mix-mode")+1] == "ensemble"
        assert argv.count("--compress") == 1
        for mode in ("fusion", "whole", "auto", "native", "classic"):
            with pytest.raises(ValueError, match="仅支持分轨混音"):
                command(str(song), "full", 5, 0, .52, False, backing_mode=backing, mix_mode=mode)
    for changes in ({"backing_mode": "native"}, {"mix_mode": "smart"}, {"mix_mode": []}):
        with pytest.raises(ValueError, match="伴奏移调|分轨混音"):
            command(str(song), "full", 5, 0, .52, False, **changes)
    info = dict(backing_mode="smart", mix_mode="auto",
                production={"plugins": ["Pro-DS", "Pro-C 2"], "fallbacks": ["混响已改用内置处理"]})
    assert gui.production_note(info) == "鼓点保护 · 历史混音 · Pro-DS · Pro-C 2 · 混响已改用内置处理"
    info["mix_mode"] = "ensemble"
    assert gui.production_note(info).startswith("鼓点保护 · 分轨混音")
    info["backing_mode"] = "parts"
    assert gui.production_note(info).startswith("分声部移调 · 分轨混音")
    assert gui.production_note(dict(info, backing_semitones=0)).startswith("伴奏原调 · 分轨混音")
    assert gui.production_note(dict(info, mix_mode="whole")).startswith("分声部移调 · 历史混音")
    assert gui.production_note({"mix_mode": ["native"]}) == "整体移调 · 历史混音"


@pytest.mark.parametrize("voice", ["stage14", "stage15", "stage20", "stage21"])
def test_desktop_harmony_preferences(tmp_path, monkeypatch, voice):
    import gui
    app = Mock(default_voice=voice)
    gui.reset_mix(app)
    app.mix_mode.set.assert_not_called()
    app.harmony_steps.set.assert_called_with(0)
    assert app.harmony_preference is None
    assert gui.harmony_available(voice, "full", False)
    assert gui.harmony_available(voice, "seven", True)
    assert not gui.harmony_available(voice, "seven", False)
    assert not gui.harmony_available(voice, "guide", True)
    assert not gui.harmony_available("stage06", "full", True)
    song = tmp_path / "song.wav"
    song.touch()
    def run(**kwargs):
        return gui.command(str(song), "full", 7, 0, .52, True, voice=voice, **kwargs)
    args = run(mix_mode="ensemble", ai_harmony=True, harmony_gain_db=-1.5)
    assert args[-3:] == ["--ai-harmony","--harmony-gain","-1.5"]
    assert "--harmony-gain" not in run(mix_mode="ensemble", harmony_gain_db=-1.5)
    for gain in (-13, 6.1, float("nan"), False):
        with pytest.raises(ValueError):
            run(mix_mode="ensemble", ai_harmony=True, harmony_gain_db=gain)
    monkeypatch.setattr(gui, "experiment_available", lambda _: True)
    info = dict(input="song.wav", voice_preset=voice, requested_pitch=7, voice_semitones=7,
                quality="full", room=.08, vocal_gain_db=0, lead_only=True, backing_mode="parts",
                mix_mode="ensemble", ai_harmony=True, harmony_gain_db=-1.5, compress=True)
    app.process, app.selected, app.takes = None, "take", {"take": info}
    app.song.get.return_value = "other.wav"
    Studio.apply_settings(app)
    assert app.harmony_preference is True
    app.harmony_steps.set.assert_called_with(-3)
    assert "AI 和声 -1.5 dB" in gui.production_note(info)
    note = gui.production_note(dict(info, harmony_processing={"converted": False}))
    assert "无独立和声" in note and "AI 和声" not in note
    info.update(ai_harmony=False, harmony_gain_db=0)
    Studio.apply_settings(app)
    assert app.harmony_preference is False
    info.update(mix_mode="whole", backing_semitones=-5, ai_harmony=True, harmony_gain_db=5)
    Studio.apply_settings(app)
    assert app.harmony_preference is False
    app.harmony_steps.set.assert_called_with(0)
    assert "改用分轨混音，AI 和声已关闭" in app.set_progress.call_args.args[1]
    assert "伴奏从 -5 改为 +7 半音" in app.set_progress.call_args.args[1]
    app.mix_mode.set.assert_not_called()
    app.backing_mode.get.return_value = "parts"
    app.pitch.get.return_value = "7"
    for mode, pitch in [("parts", "+7"), ("smart", "-5")]:
        app.backing_mode.get.return_value = mode
        Studio.pitch_hint(app)
        assert f"伴奏 {pitch} 半音" in app.advice.configure.call_args.kwargs["text"]


def test_restore_old_and_new_separation_settings(monkeypatch):
    info = dict(input="song.wav", voice_preset="selected", requested_pitch=5, voice_semitones=5,
                quality="ensemble", index_rate=.61, room=.145, vocal_gain_db=0, lead_only=True)
    app = Mock(process=None, selected="take", takes={"take": info})
    app.song.get.return_value = "other.wav"
    Studio.apply_settings(app)
    app.fullness.set.assert_called_with("base")
    app.quality.set.assert_called_with("full")
    app.lead.set.assert_called_with(True)
    app.dereverb.set.assert_called_with(True)
    app.index_percent.set.assert_called_with(61)
    app.backing_mode.set.assert_called_with("parts")
    app.pitch_engine.set.assert_called_with("base")
    assert "伴奏移调改用 A" in app.set_progress.call_args.args[1]
    assert "改用分轨混音" in app.set_progress.call_args.args[1]
    app.compress.set.assert_called_with(False)
    for mode in ("fusion", "whole", "auto"):
        info.update(mix_mode=mode)
        Studio.apply_settings(app)
        assert "改用分轨混音" in app.set_progress.call_args.args[1]
        assert info["mix_mode"] == mode
    for backing in ("parts", "smart"):
        info.update(mix_mode="fusion", backing_mode=backing)
        Studio.apply_settings(app)
        app.backing_mode.set.assert_called_with("parts")
        app.pitch_engine.set.assert_called_with("base")
        assert info["backing_mode"] == backing
        assert "改用分轨混音" in app.set_progress.call_args.args[1]
    info.update(quality="seven", voice_preset="archPitch", fullness="both", lead_only=False, dereverb=True,
                backing_mode="smart", mix_mode="native", compress=True)
    Studio.apply_settings(app)
    app.backing_mode.set.assert_called_with("parts")
    assert info["backing_mode"] == "smart"
    app.mix_mode.set.assert_not_called()
    app.compress.set.assert_called_with(True)
    app.fullness.set.assert_called_with("both")
    app.quality.set.assert_called_with("seven")
    app.lead.set.assert_called_with(False)
    app.dereverb.set.assert_called_with(True)
    info.update(quality="full", dereverb=False)
    Studio.apply_settings(app)
    app.quality.set.assert_called_with("full")
    app.lead.set.assert_called_with(True)
    app.dereverb.set.assert_called_with(True)
    monkeypatch.setattr(assets, "harmonic_preset", lambda: {})
    info.update(voice_preset="harmonic", fullness="rich")
    Studio.apply_settings(app)
    app.voice.set.assert_called_with("harmonic")
    app.fullness.set.assert_called_with("natural")
    assert "自然档" in app.set_progress.call_args.args[1]
    for mode in ("clean", "smooth"):
        info.update(fullness=mode)
        Studio.apply_settings(app)
        app.fullness.set.assert_called_with(mode)
    info.pop("fullness")
    Studio.apply_settings(app)
    app.fullness.set.assert_called_with("natural")
    monkeypatch.setattr(assets, "silk_preset", lambda: {})
    info.update(voice_preset="silk", fullness="natural")
    Studio.apply_settings(app)
    app.voice.set.assert_called_with("silk")
    app.fullness.set.assert_called_with("natural")
    info.update(voice_preset="stage06", fullness="smooth")
    stage = Mock(side_effect=ValueError("验收未完成"))
    monkeypatch.setattr(assets, "stage06_preset", stage)
    app.voice.set.reset_mock()
    Studio.apply_settings(app)
    app.voice.set.assert_not_called()
    stage.side_effect = None
    Studio.apply_settings(app)
    app.voice.set.assert_called_once_with("stage06")
    app.fullness.set.assert_called_with("natural")


def test_share_only_exact_stems(tmp_path):
    report = {"input_sha256": "example", "samples_per_channel": 2048}
    a, b = tmp_path / "old", tmp_path / "new"
    x = np.random.default_rng(10).normal(0, .1, (2048, 2)).astype("f")
    for folder in (a, b):
        folder.mkdir()
        (folder/"处理记录.json").write_text(json.dumps(report), "utf8")
        for name in STEMS:
            audio.save(folder/name, x)
    x[100, 0] += .001
    audio.save(b/STEMS[1], x)
    with (b/STEMS[0]).open("r+b") as f:
        f.seek(60)
        f.write(b"\0"*4)
    assert same_stem(a/STEMS[0], b/STEMS[0])
    assert not same_stem(a/STEMS[1], b/STEMS[1])
    assert not share_stems(b, dict(report, input_sha256="different"))
    probe = tmp_path / "link"
    try:
        os.link(a/STEMS[0], probe)
    except OSError:
        assert not share_stems(b, report)
        assert (b/STEMS[0]).is_file() and not (a/STEMS[0]).samefile(b/STEMS[0])
        return
    probe.unlink()
    assert share_stems(b, report) == [STEMS[0]]
    assert (a/STEMS[0]).samefile(b/STEMS[0])
    assert not (a/STEMS[1]).samefile(b/STEMS[1])
    assert not share_stems(a, report)
    (a/STEMS[0]).unlink()
    assert (b/STEMS[0]).is_file()
