"""Small CPU checks of the listening controls and the non-destructive stem routing."""
import numpy as np
import pytest
from training import sep_render as sr


def test_fixed_backing_and_residuals(monkeypatch):
    # A simple exact decomposition with a different note in each source.
    t = np.arange(sr.SR*2) / sr.SR
    def tone(freq):
        return .08 * np.repeat(np.sin(2*np.pi*freq*t)[:, None], 2, axis=1).astype("f")
    dry, wet, harmony, music = (tone(n) for n in (220, 225, 330, 120))
    lead = dry + wet
    seven = lead + harmony
    song = seven + music
    inputs = dict(song=song, A=seven+tone(93), B=dry, C=seven, lead=lead)
    class Analysis:
        def analyze(self, x, step):
            return x, np.ones(200), [0,200], dict(rvc_semitones=5, backing_semitones=5, vocal_post_semitones=0)
    monkeypatch.setattr(sr.m, "yield_to_studio", lambda: None)
    monkeypatch.setattr(sr, "enhance", lambda x, *a, **kw: x)
    monkeypatch.setattr(sr.voice, "convert", lambda x, *a, **kw: np.zeros(len(x)))
    monkeypatch.setattr(sr.audio, "ride_voice", lambda x,y: y)
    monkeypatch.setattr(sr, "lift_voice", lambda x,*a,**kw: x)
    monkeypatch.setattr(sr, "compress_vocal", lambda x: x)
    monkeypatch.setattr(sr.audio, "shift_stereo", lambda x,step: x)
    monkeypatch.setattr(sr.audio, "room", lambda x,room: np.zeros_like(lead))
    waves, _, _ = sr.render(Analysis(), None, inputs, slice(None), {})
    np.testing.assert_allclose(waves["B_mix"], music+harmony, atol=1e-6)
    np.testing.assert_allclose(waves["C_mix"], music, atol=1e-6)
    np.testing.assert_allclose(waves["harmony"], harmony, atol=1e-6)
    np.testing.assert_allclose(waves["reverb"], wet, atol=1e-6)
    np.testing.assert_allclose(waves["B_vocals"]+waves["harmony"]+waves["reverb"], seven, atol=1e-6)


def test_attenuation_requires_local_change():
    t = np.arange(sr.SR*3) / sr.SR
    a = np.column_stack([.2*np.sin(440*np.pi*t)]*2).astype("f")
    b = a.copy()
    b[sr.SR:sr.SR+sr.SR//2] *= .1
    result = sr.analyze_stems(dict(A=a, C=a*.5, lead=a*.5, B=b), slice(None))
    changes = result["changes"]
    assert changes["A->C"]["attenuated_over_6db_s"] == 0
    assert changes["C->B"]["attenuated_over_6db_s"] == pytest.approx(.5, abs=.02)
    assert 1 <= changes["C->B"]["review"][0]["offset_s"] <= 1.25
