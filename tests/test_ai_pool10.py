"""Synthetic, CPU-only checks for the dataset 10 AI provenance and slicing stage."""
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from training import ai_pool10 as pool


def tone(freq=650., count=100, strength=.12):
    t = np.arange(count*441)/44100.
    x = .20*np.sin(2*np.pi*freq*t) + strength*np.sin(4*np.pi*freq*t)
    return np.column_stack((x,x*.81)).astype("f")


def test_frames_are_half_open():
    assert pool.boundaries([True,True,False,False,True]) == [[0.,.02],[.04,.05]]
    assert pool.boundaries([False,True,False],2)==[]
    assert pool.boundaries([False]*30)==[]


def test_silence_and_low_notes_are_not_falsetto():
    for wave in (tone()*0, tone(210.,strength=.01)):
        result=pool.features(wave)
        assert result["falsetto_s"]==result["c5_s"]==0.
        assert result["high_ranges"]==result["falsetto_ranges"]==[]


def test_harmonics_not_just_pitch():
    strong=pool.features(tone(625.,strength=.18))
    light=pool.features(tone(625.,strength=.04))
    assert strong["c5_s"]>.9 and light["c5_s"]>.9
    assert light["falsetto_s"]>.8 and not strong["falsetto_s"]
    assert light["falsetto_confirmed"] is False


def test_time_collisions_are_by_origin():
    a=dict(start_s=15.,end_s=18.,source_sha256="a",bvid="b")
    assert not pool.overlap(a,dict(a,start_s=18.,end_s=22.))
    assert pool.overlap(a,dict(a,start_s=17.,source_sha256="other"))
    assert pool.overlap(a,dict(a,end_s=17.,bvid="linked"))
    assert not pool.overlap(a,dict(a,bvid="linked",source_sha256="other"))


@pytest.fixture
def entry(tmp_path,monkeypatch):
    monkeypatch.setattr(pool,"ROOT",tmp_path)
    monkeypatch.setattr(pool,"BASE",tmp_path/"candidate")
    monkeypatch.setattr(pool,"M",tmp_path/"input")
    pool.M.mkdir()
    path=pool.M/"a.wav"
    sf.write(path,tone(count=300),pool.SR,subtype="FLOAT")
    return dict(id="AI100",origin="AI翻唱",bvid="BVexample",url="https://www.bilibili.com/video/BVexample/",
                file=path.name,sha256=pool.digest(path),source_sha256="origin",title="演示",
                start_s=55.31,end_s=57.28,offset_s=55.)


def test_lossless_excerpt_and_deterministic_rerun(entry):
    src,wave=pool.extract(entry,(set(),set()))
    assert np.array_equal(wave,tone(count=300)[31*441:228*441])
    one=pool.export(entry,src,wave,{})
    assert one["duration_s"]==1.97
    assert one==pool.export(entry,src,wave,{})
    sf.write(pool.BASE/"原片"/"AI100.wav",wave*.5,pool.SR,subtype="FLOAT")
    with pytest.raises(ValueError,match="副本不一致"):
        pool.export(entry,src,wave,{})


@pytest.mark.parametrize("field,value", [("sha256","wrong"),("origin","真人歌曲分轨"),
    ("source_sha256","banned"),("title","《黑色幽默》现场"),("title","浪漫血液"),
    ("title","僕は…"),("title","猛独が襲う · 1st LIVE"),("start_s",54.),("end_s",59.),("file","../a.wav")])
def test_blocked_or_tampered_source(entry,field,value):
    with pytest.raises(ValueError):
        pool.extract({**entry,field:value},(set(),{"banned"}))
