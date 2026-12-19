"""Synthetic and local CPU checks for the frozen 174-item human pool."""
import json
import numpy as np
import pytest
import soundfile as sf
from scipy.io import wavfile

from training import real_pool10 as pool


def item(**kw):
    base=dict(title="练习曲", bvid="BV1234567890", source_sha256="a"*64, start=0.,end=2.)
    return dict(base, **kw)


def test_check_groups_rejects_even_partial_overlap():
    pool.check_groups([item(),item(start=2.,end=3.)],[])
    with pytest.raises(ValueError,match="重叠"):
        pool.check_groups([item(),item(start=1.99,end=3.)],[])


def test_known_prior_requires_bound_operation():
    receipt = dict(sha256="abc",source="source",models=["vocal_only"])
    assert not pool.known_dereverb(receipt, "abc","source")
    assert pool.known_dereverb(dict(receipt, dry_model="dereverb_test"), "abc","source")
    assert pool.known_dereverb(dict(receipt, models=["dereverb_test"]), "abc","source")
    with pytest.raises(ValueError):
        pool.known_dereverb(receipt, "def","source")


@pytest.mark.parametrize("changes",[
    {"title":"练习曲 · 1st LIVE"}, {"bvid":"BV1234567890"}, {"input_sha256":"a"*64}
])
def test_reject_same_title_source_or_video_as_holdout(changes):
    other=item(title="另一首",bvid="BV1234567891",source_sha256="b"*64)
    other.update(changes)
    with pytest.raises(ValueError,match="交叉"):
        pool.check_groups([item()],[other])


@pytest.mark.parametrize("sr,ch",[(44100,1),(44100,2),(48000,2)])
def test_float_cut_exact(tmp_path,sr,ch):
    rng=np.random.default_rng(9)
    x=rng.uniform(-.7,.8,(sr*3,ch)).astype("f")
    path=tmp_path/"clip.wav"
    wavfile.write(path,sr,x)
    data,fs=pool.decode(path)
    y=pool.cut(data,fs,.33,2.82)
    assert fs==sr and sf.info(path).subtype=="FLOAT"
    assert np.array_equal(x[33*(sr//100):282*(sr//100)],y)


def test_cut_never_pads_or_accepts_broken_audio():
    x=np.ones((44100,2),"f")
    for a,b in [(-.02,.91),(0,1.01),(.323,.7),(.4,.4)]:
        with pytest.raises(ValueError):
            pool.cut(x,44100,a,b)
    for bad in (np.nan,0,np.inf):
        with pytest.raises(ValueError):
            pool.cut(x*bad,44100,0,1)


def test_alignment_checks_shape_and_time():
    t=np.arange(80000)/40000
    y=np.sin(2*np.pi*(233*t+85*t*t)).astype("f")
    assert pool.alignment(y[:,None],40000,y*.2)>.999
    assert pool.alignment(y[:,None],40000,np.roll(y,400))<.4
    with pytest.raises(ValueError, match="时长"):
        pool.alignment(y[:,None],40000,y[5:])


def test_verified_persist_does_not_rewrite(tmp_path):
    p=tmp_path/"check.json"
    row={"train":["T167",3.81]}
    pool.persist(p,row,False)
    assert json.loads(p.read_text("utf8"))==row
    pool.persist(p,row,True)
    with pytest.raises(ValueError):
        pool.persist(p,{"train":[]},True)
    assert json.loads(p.read_text("utf8"))==row
