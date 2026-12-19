import numpy as np
import soundfile as sf
import pytest

from cover import audio
from training import whole_compare as comp


def test_whole_track_gain_keeps_quiet_opening(tmp_path):
    # Give both versions a very different verse to chorus contrast.
    t = np.arange(5*audio.SR)/audio.SR
    lead = .2*np.sin(2*np.pi*286*t)
    a = np.stack([lead, lead], axis=1).astype("f")
    b = a*np.where(t < 2, .15, 1.3).astype("f")[:, None]
    files = comp.pair(tmp_path, a, b)
    assert abs(files["H"]["lufs"]-files["K"]["lufs"]) < .01
    assert min(row["trim_db"] for row in files.values()) < 0
    assert max(row["trim_db"] for row in files.values()) == 0.
    for name, ref in zip("HK", (a, b)):
        x = sf.read(tmp_path/(name+".wav"), dtype="float32")[0]
        np.testing.assert_allclose(x, ref*audio.gain(files[name]["trim_db"]), atol=4.e-7)


def test_reject_duplicate_or_misaligned_audio(tmp_path):
    t = np.arange(2*audio.SR)/audio.SR
    a = np.tile((.16*np.sin(2*np.pi*315*t))[:, None], (1, 2)).astype("f")
    with pytest.raises(ValueError, match="版本重复"):
        comp.pair(tmp_path, a, a.copy())
    with pytest.raises(ValueError, match="帧数"):
        comp.pair(tmp_path, a, a[1:])
