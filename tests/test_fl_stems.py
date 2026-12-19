import json

import numpy as np
import pytest
import soundfile as sf

from cover.fl_stems import TRACKS, export_mix


@pytest.mark.parametrize("compressed,shift",[(True,5),(False,0)])
def test_aligned_mix_and_preserve_edits(tmp_path,compressed,shift):
    size=66001
    rng=np.random.default_rng(244)
    direct=rng.normal(0,.04,size).astype("f")
    backing=rng.normal(0,.04,(size,2)).astype("f")
    wet=direct[:,None]*10**(-3/20)+rng.normal(0,.02,(size,2)).astype("f")
    for file,x in (("07_混音用伴奏.wav" if shift else "02_原伴奏.wav",backing),
                   ("05_AI干声.wav",direct),("06_AI人声混音轨.wav",wet)):
        sf.write(tmp_path/file,x,44100,subtype="FLOAT")
    data=dict(samples_per_channel=size,lead_only=False,backing_semitones=shift,
              mix_gain_db=-2,vocal_gain_db=-3,compress=compressed)
    (tmp_path/"处理记录.json").write_text(json.dumps(data),"utf8")
    folder=export_mix(tmp_path)
    assert folder==export_mix(tmp_path)
    assert ("已经轻压缩" in (folder/"混音说明.txt").read_text("utf-8-sig"))==compressed
    sources=[]
    for name in TRACKS:
        path=folder/name
        assert sf.info(path).subtype=="FLOAT"
        samples,sr=sf.read(path)
        assert sr==44100 and samples.shape==(size,2)
        sources.append(samples)
    np.testing.assert_allclose(sum(sources),(backing+wet)*10**(-7/20),atol=1e-7)
    np.testing.assert_allclose(sources[1][:,0],direct*10**(-10/20),atol=1e-7)
    edited=folder/TRACKS[1]
    edited.write_bytes(b"edit")
    assert export_mix(tmp_path)!=folder
    assert edited.read_bytes()==b"edit"
