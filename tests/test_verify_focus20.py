from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from training import verify_focus20 as check


def records(tmp_path, monkeypatch):
    """Synthetic stereo data and fake conversion. Never import the inference stack."""
    sr = 8000
    mix = np.tile(.1 * np.sin(np.arange(16 * sr) * .2)[:, None], (1, 2)).astype("f")
    published = tmp_path / "published" / "song1" / "pure20.wav"
    published.parent.mkdir(parents=True)
    sf.write(published, mix * .8, sr, subtype="PCM_24")
    work = tmp_path / "work"
    work.mkdir()
    indices, controls, attempts = [], [], []
    monkeypatch.setattr(check.thermal, "pause_if_hot", lambda: controls.append("temperature"))

    def scores(value, high):
        return {
            scope: dict(source_seconds=length, source_threshold_hz=threshold,
                        detected_pct=100, within_50_cents_pct=value)
            for scope, length, threshold in [
                ("all", 12.5, 75), ("upper_decile", 1.25, 450),
                ("target_c5", high, 440 * 2 ** ((3 - 5) / 12)),
            ]
        }

    guide = {"pitch_plan": {"voice_semitones": 5}}
    references = [
        dict(title=f"曲目{i}", artist="歌手", pitch=5, start=40 + i, duration=16,
             source=str(i), guide=guide, hashes={"pure20": check.digest(published)},
             separation=dict(source=str(i), recipe="ensemble", start_frame=(36 + i) * sr),
             praat={"pure20": scores(95, high), "control": scores(93, high)})
        for i, high in enumerate([.5, .49], 1)
    ]

    def extract(path, start, duration, lead, device, progress, *, pool, cache_only):
        index = int(path.stem[-1]) - 1
        ref = references[index]
        indices.append(index)
        assert cache_only is True and device == "cpu" and not lead
        assert duration == 24 and start == ref["start"] - 4
        x = np.zeros((sr * 24, 2), dtype="f")
        return x, x, x, dict(ref["separation"], hit=True, computed=0)

    def convert(vocal, backing, step, keys):
        attempts.append(keys)
        assert step == 5
        high = [.5, .49][indices[-1]]
        return [mix.copy() for _ in keys], {
            k: scores(95 if k == "pure20" else 97, high) for k in keys
        }, guide

    session = SimpleNamespace(out=tmp_path / "published", identities={}, pool={}, convert=convert)
    pipeline = SimpleNamespace(
        SR=sr, WINDOW=24, LENGTH=16, RATE=.52, MARGIN=4,
        yield_to_studio=lambda: controls.append("yield"), match_loudness=lambda _: None,
        stem_library=SimpleNamespace(extract=extract),
    )
    paths = [tmp_path / "song1.m4a", tmp_path / "song2.m4a"]
    return (session, references, references, paths, work, pipeline), attempts, controls, published


def test_resume_uses_only_cached_windows_and_keeps_original(tmp_path, monkeypatch):
    args, attempts, controls, published = records(tmp_path, monkeypatch)
    session, _, references, _, work, pipeline = args
    sha = check.digest(published)
    convert = session.convert

    def interrupt(*params, **kwargs):
        if len(attempts):
            raise KeyboardInterrupt()
        return convert(*params, **kwargs)

    session.convert = interrupt
    with pytest.raises(KeyboardInterrupt):
        check.evaluate(*args)
    assert check.read(work / check.RESULT)["completed"] == 1
    session.convert = convert
    check.evaluate(*args)
    check.evaluate(*args)
    result = check.read(work / check.RESULT)
    assert result["status"] == "done" and result["completed"] == 2
    assert attempts == [("pure20", "focus20"), ("focus20",)]
    assert controls.count("yield") == controls.count("temperature") >= 3
    assert result["summary"]["target_c5"]["songs"] == 1
    pairs = result["summary"]["all"]["pairs"]
    assert pairs["focus20-pure20"]["mean"] == 2
    assert pairs["focus20-control"]["ci"] == [4, 4]
    assert set(p.name for p in work.iterdir()) == {check.RESULT, check.REPORT}
    assert check.digest(published) == sha
    references[1]["pitch"] = 7
    with pytest.raises(ValueError, match="续跑检查"):
        check.evaluate(*args)


@pytest.mark.parametrize("mismatch", ["cache", "metrics", "audio"])
def test_first_song_failure_does_not_continue(tmp_path, monkeypatch, mismatch):
    args, attempts, _, _ = records(tmp_path, monkeypatch)
    session, _, references, _, work, pipeline = args
    if mismatch == "cache":
        def cache_miss(*args, **kwargs):
            assert kwargs["cache_only"] is True
            raise ValueError("缺少缓存")
        pipeline.stem_library.extract = cache_miss
    elif mismatch == "metrics":
        references[0]["praat"]["pure20"]["all"]["within_50_cents_pct"] -= 1
    else:
        pipeline.match_loudness = lambda clips: clips[0].fill(0)
    with pytest.raises(ValueError, match="缓存|复测|残差"):
        check.evaluate(*args)
    assert len(attempts) <= 1 and not list(work.iterdir())
