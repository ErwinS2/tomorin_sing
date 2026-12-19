"""Small synthetic waveforms protect the legacy E originals during publication."""
import hashlib

import numpy as np
import pytest
import soundfile as sf

from training import classic09 as c


def test_common_ceiling_allows_unchanged_e():
    pair = {"E":dict(lufs=-12,peak=-1.2), "C":dict(lufs=-10,peak=0)}
    assert c.paired_target(-16.115, pair) == -16.115
    pair["C"].update(lufs=-17,peak=-1)
    assert c.paired_target(-16, pair) == -17.25
    pair["E"]["peak"] = float("nan")
    with pytest.raises(ValueError):
        c.paired_target(-16, pair)


def test_shared_e_is_never_overwritten(tmp_path):
    n = 88200
    t = np.arange(n) / 44100
    y = (.11*np.sin(2*np.pi*t*440)).astype("f")
    path = tmp_path/"input.npy"
    np.save(path,y)
    assert c.samples(path).shape == (n,2)
    info = dict(input=c.digest(path), lufs=float(c.audio.loudness(c.samples(path))))
    out = tmp_path/"E_dry.wav"
    old = tmp_path/"E_original.wav"
    c.emit(path, old, info, -16., n)
    sha = hashlib.sha256(old.read_bytes()).hexdigest()
    assert sf.info(old).subtype == "PCM_24"
    assert abs(info["output_lufs"]+16.) < .005
    try:
        out.hardlink_to(old)
    except OSError as error:
        pytest.skip(str(error))
    c.emit(path, out, info.copy(), -16., n, (old,info))
    assert old.samefile(out)
    with pytest.raises(ValueError):
        c.emit(path, out, info.copy(), -17., n, (old,info))
    assert old.samefile(out)
    c.emit(path, out, info.copy(), -17., n)
    assert not old.samefile(out)
    assert c.digest(old) == sha
    assert not list(tmp_path.glob("*.part.wav"))
