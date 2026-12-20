import json
from contextlib import ExitStack
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from audition import Engine, Tracks, SR
from cover.listening import Listening


def test_switching_uses_same_sample_and_survives_missing_source(tmp_path):
    x = np.random.default_rng(2).normal(0, .1, (SR, 2)).astype("f")
    for name, values in [("成品", x), ("01_人声", .75*x), ("02_伴奏", .25*x), ("05_干声", x[:,0])]:
        sf.write(tmp_path/(name+".wav"), values, SR, subtype="FLOAT")
    info = {"original_lufs":-12, "final_lufs":-15}
    (tmp_path/"处理记录.json").write_text(json.dumps(info), "utf8")
    with ExitStack() as stack:
        tracks = Tracks(tmp_path, stack)
        assert tracks.available == frozenset(range(5))
        assert len(tracks.waveform()) <= 240
        ref = x[12345:12857]
        np.testing.assert_allclose(tracks.read(0, 12345, 512), ref)
        np.testing.assert_allclose(tracks.read(1, 12345, 512), ref * 10**(-3/20), atol=1e-7)
        np.testing.assert_allclose(tracks.read(2, 12345, 512)[:,1], ref[:,0])
        np.testing.assert_allclose(tracks.read(3, 12345, 512) + tracks.read(4, 12345, 512), ref)


@pytest.mark.parametrize("converted", [True, False])
def test_ensemble_tracks_and_shortcuts(tmp_path, converted):
    x = np.random.default_rng(8).normal(0, .1, (2048, 2)).astype("f")
    for name, data in [("成品", x), ("01_人声", .8*x), ("02_伴奏", .2*x),
                       ("05_干声", x[:,0]), ("09_AI和声", .25*x*converted), ("10_纯乐器", .5*x)]:
        sf.write(tmp_path / (name+".wav"), data, SR, subtype="FLOAT")
    info = dict(original_lufs=-11, final_lufs=-12, ai_harmony=True,
                harmony_processing={"converted": converted})
    report = tmp_path / "处理记录.json"
    report.write_text(json.dumps(info), "utf8")
    with ExitStack() as stack:
        tracks = Tracks(tmp_path, stack)
        assert tracks.available == (set(range(7)) if converted else {0, 1, 2, 3, 4, 6})
        np.testing.assert_allclose(tracks.read(6, 500, 50), .5*x[500:550])
        if converted:
            np.testing.assert_allclose(tracks.read(5, 500, 50), .25*x[500:550])
        else:
            with pytest.raises(ValueError):
                tracks.read(5, 0, 50)
    engine = Engine(tmp_path)
    engine.stop.set()  # Load the report and tracks without opening an audio device.
    engine.work()
    assert engine.available == tracks.available
    player = Mock(engine=engine, track=0, frames=0, buttons=[Mock() for _ in range(7)])
    Listening._refresh(player)
    assert player.frames == 2048
    assert ("无独立和声" in player.info.configure.call_args.kwargs["text"]) == (not converted)
    Listening._buttons(player)
    assert player.buttons[5].grid_remove.called == (not converted)
    assert player.buttons[6].grid.called
    engine.waveforms.update({5: [], 6: []})
    Listening.switch(player, 5)
    assert engine.track == (5 if converted else 0)
    Listening.switch(player, 6)
    assert engine.track == 6
    assert json.loads(report.read_text("utf8")) == info
