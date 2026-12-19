import json
from contextlib import ExitStack

import numpy as np
import soundfile as sf

from audition import Tracks, SR


def test_switching_uses_same_sample_and_survives_missing_source(tmp_path):
    x = np.random.default_rng(2).normal(0, .1, (SR, 2)).astype("f")
    for name, values in [("成品", x), ("01_人声", .75*x), ("02_伴奏", .25*x), ("05_干声", x[:,0])]:
        sf.write(tmp_path/(name+".wav"), values, SR, subtype="FLOAT")
    info = {"original_lufs":-12, "final_lufs":-15}
    (tmp_path/"处理记录.json").write_text(json.dumps(info), "utf8")
    with ExitStack() as stack:
        tracks = Tracks(tmp_path, stack)
        assert len(tracks.waveform()) <= 240
        ref = x[12345:12857]
        np.testing.assert_allclose(tracks.read(0, 12345, 512), ref)
        np.testing.assert_allclose(tracks.read(1, 12345, 512), ref * 10**(-3/20), atol=1e-7)
        np.testing.assert_allclose(tracks.read(2, 12345, 512)[:,1], ref[:,0])
        np.testing.assert_allclose(tracks.read(3, 12345, 512) + tracks.read(4, 12345, 512), ref)
