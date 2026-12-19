import numpy as np
import pytest
import soundfile as sf

from cover import audio, voice
from cover.separate import overlap_add
from sing import args_for


def tone(hz=220, seconds=3):
    x = np.sin(2*np.pi*hz*np.arange(audio.SR*seconds)/audio.SR).astype("f") * .17
    return np.stack((x, .9*x), axis=1)


@pytest.mark.parametrize("hz,step", [(137,12), (262,0), (370,0), (630,-12)])
def test_register(hz, step):
    f0 = np.full(800, hz, dtype="f")
    f0[:100] = 0
    plan = voice.pitch_plan(f0, np.ones(len(f0)), "auto")
    assert plan["voice_semitones"] == step
    assert plan["backing_semitones"] == 0
    assert plan["voiced_seconds"] == 7


def test_key_conservation_and_rest():
    for s in range(-12, 13):
        p = voice.pitch_plan(np.full(60, 220), np.ones(60), s)
        assert (p["voice_semitones"]-p["backing_semitones"]) % 12 == 0
        assert abs(p["backing_semitones"]) <= 6
    with pytest.raises(ValueError, match="主唱"):
        voice.pitch_plan(np.zeros(200), np.ones(200), "auto")
    assert voice.quantize(np.array([0, 50, 1100, 1800])).tolist() == [1, 1, 255, 255]


def test_long_form_cuts():
    x = np.ones(16000*90, dtype="f") * .1
    pitch = np.full(9000, 200.)
    pitch[1600:1630] = 0
    cuts = voice.boundaries(x, pitch)
    assert cuts[0] == 0 and cuts[-1] == 9000 and 1600 < cuts[1] < 1630
    assert max(np.diff(cuts)) <= 2200
    assert not any(i%2 for i in cuts)


@pytest.mark.parametrize("n", [1600, 8192, 50003])
def test_chunk_reconstruction(n):
    x = np.random.default_rng(4).random((n,2), dtype="f")
    y = overlap_add(x, 8192, 4, lambda block: block, lambda *_: None)
    assert y.shape == x.shape
    assert np.max(np.abs(x-y)) < 5e-7


def test_mix_and_write(tmp_path):
    x = tone()
    x[:audio.SR//2] = 0
    dry = audio.ride_voice(x, .4*x[:, 0]+.0001)
    assert np.max(np.abs(dry[:audio.SR//4])) < .00001
    mix, wet, measurements = audio.master(x, x*.2, dry, 0, .065)
    assert mix.shape == wet.shape == x.shape and np.isfinite(mix).all()
    assert measurements["true_peak_dbtp_4x"] <= -1
    path = tmp_path/"一段 歌曲.wav"
    audio.save(path, mix, True)
    assert sf.info(path).subtype == "PCM_24"
    assert np.allclose(audio.decode(path, 0, None), mix, atol=2e-6)
    assert len(audio.decode(path, .3, 1.2)) == 52920
    assert args_for([str(path), "--pitch", "-8"]).pitch == -8
    with pytest.raises(SystemExit):
        args_for([str(path), "--duration", "nan"])


@pytest.mark.parametrize("step", [-6, -3, 1, 3, 6])
def test_transpose(step):
    x = tone()
    assert audio.shift_stereo(x, 0) is x
    y = audio.shift_stereo(x, step)
    hz = np.argmax(np.abs(np.fft.rfft(y[audio.SR:2*audio.SR, 0])))
    assert abs(hz - 220 * 2**(step/12)) < 1
    assert x.shape == y.shape


def test_peak_margin():
    x = tone(997)
    x[12000, 0] = 1.6
    y, _, _ = audio.master(x, x, x[:,0]*.5, 0, 0)
    assert audio.true_peak(y) == pytest.approx(-1.1, abs=.01)


@pytest.mark.parametrize("lead_only", [False, True])
def test_instrumental_sections(lead_only):
    vocals = np.ones((3*audio.SR, 2), dtype="f")
    lead = vocals*.6 if lead_only else vocals
    audio.preserve_instrumentals(vocals, lead, [(0, 1), (2, 4)])
    assert not lead[:audio.SR//2].any() and not vocals[-audio.SR//2:].any()
    assert np.allclose(vocals[audio.SR:2*audio.SR], 1.)
    assert np.max(np.abs(np.diff(lead[:, 0]))) < .001
    assert np.allclose(lead, vocals*(.6 if lead_only else 1.))
