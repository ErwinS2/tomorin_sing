"""CPU checks, including an opt-in in-memory VST3 test on a historical excerpt."""
import os
import numpy as np
import pytest

from training import mix11 as m
from training.sources07 import read, write


def make_input(monkeypatch, tmp_path):
    sr = m.fast.SR
    y = (.09*np.sin(2*np.pi*320*np.arange(sr*2)/sr)).astype("f")
    y[sr:sr+8] = .8
    x = {k:np.repeat(y[:,None],2,axis=1) for k in ("song", "lead", "guide", "band")}
    x["hz"] = np.full(200, 320., dtype="f")
    folder = tmp_path/"0"
    (folder/"dry").mkdir(parents=True)
    plan = dict(voice_semitones=7, backing_semitones=7, rvc_semitones=7,
                vocal_post_semitones=0, synthesis_seed=2026)
    j = dict(mode="parts",semitones=7,fallbacks=[],analysis_passes=1)
    row = dict(plan=plan,back=j,n=len(y),files=dict(band="J"))
    write(folder/"source.json",row)
    sha = m.digest(folder/"source.json")
    for key in ("E","G"):
        path = folder/"dry"/(key+".npy")
        np.save(path,y,allow_pickle=False)
        write(path.with_suffix(".json"), dict(sha256=m.digest(path),input=sha,frames=len(y),
                                             seed=2026,plan=plan))
    monkeypatch.setattr(m.src,"BASE",tmp_path)
    monkeypatch.setattr(m.src,"freeze",lambda:None)
    monkeypatch.setattr(m.src,"load",lambda i:(x,row))
    monkeypatch.setattr(m.audit,"verify",lambda:"lock")
    monkeypatch.setattr(m.audit,"PLUGINS",{str(k):folder/"source.json" for k in range(6)})
    return folder,x,y,row


def _fake_metrics():
    fx = {k:{} for k in m.audit.PLUGINS}
    fx.update({"Pro-C 2":dict(ratio="2.00:1"),"Pro-C 2 · 总线":dict(ratio="1.35:1")})
    return dict(mix_gain_db=0.,production=dict(
        parameters=dict(room=.08,compress=True), plugin_settings=fx,
        plugins=list(m.audit.PLUGINS),fallbacks=[]))


def test_wrong_pitch_audio_or_fallback_are_rejected(monkeypatch,tmp_path):
    folder,x,y,row = make_input(monkeypatch,tmp_path)
    m._checked_input(0,"E")
    row["back"]["semitones"] = -5
    with pytest.raises(ValueError,match="调号"):
        m._checked_input(0,"E")
    row["back"]["semitones"] = 7
    np.save(folder/"dry"/"E.npy", y[:-1])
    with pytest.raises(ValueError,match="指纹"):
        m._checked_input(0,"E")
    prod = _fake_metrics()["production"]
    m._chain(prod,None)
    prod["fallbacks"] = ["silent"]
    with pytest.raises(ValueError,match="回退"):
        m._chain(prod,None)
    prod["fallbacks"] = []
    with pytest.raises(ValueError,match="快压"):
        m._chain(prod,{})
    monkeypatch.setattr(m.whole,"render",lambda *a,**k:(x["song"][:-1],None,y,None,_fake_metrics()))
    with pytest.raises(ValueError,match="时间轴"):
        m._print_mix(x,y,None)


def test_pair_from_one_immutable_source(monkeypatch,tmp_path):
    folder,x,y,_ = make_input(monkeypatch,tmp_path)
    heard = []
    def render(song,band,dry,*a,**k):
        assert not band.flags.writeable and np.array_equal(band[:,0],y)
        heard.append(dry.copy())
        wet = np.repeat((dry*.2)[:,None],2,axis=1)
        return wet+.1*band,wet,dry,.1*band,_fake_metrics()
    def measure(ref,signal):
        data = dict(frames=len(signal),onsets=dict(eligible=100,weak=3,lost=0),
                    errors=dict(level_db=2.),pitch_pct=95.,risk_db={},body_db=[-2.,-4.,-5.])
        return data,np.array([20*np.log10(abs(signal).max())]),np.zeros(2)
    monkeypatch.setattr(m.audit,"reference",lambda *a:None)
    monkeypatch.setattr(m.audit,"measure",measure)
    monkeypatch.setattr(m.whole,"render",render)
    control = m.mix(0,"E")
    results = m.mix(0,"G")
    assert results == m.mix(0,"G",verify=True)
    assert set(control) == {"E"} and set(results) == {"G","G2"}
    assert results["G2"]["compression"]["passed"]
    assert results["G"]["voice"] == results["G2"]["voice"]
    assert len(heard) == 3 and np.array_equal(heard[0],y) and np.array_equal(heard[1],y)
    assert np.array_equal(heard[2],m.fast.fast(y)[0])
    path = folder/"mix"/"G.json"
    write(path,dict(read(path),source="altered"))
    with pytest.raises(ValueError,match="改变"):
        m.mix(0,"G",verify=True)


@pytest.mark.skipif(os.environ.get("MIX11_VST_TEST")!="1",reason="需本机 VST3")
def test_historical_desktop_vst_excerpt():
    prior = m.audit.prior
    prior.freeze()
    m.audit.verify()
    x,_ = prior.load(1)
    sl = slice(20*m.fast.SR,80*m.fast.SR)
    z = {k:x[k][sl] for k in ("song","lead","band","guide")}
    z["hz"] = x["hz"][2000:8000]
    for arr in z.values():
        arr.setflags(write=False)
    dry = np.load(prior.BASE/"1"/"dry"/"F.npy",allow_pickle=False,mmap_mode="r")[sl]
    initial = dry.copy()
    _,stage = m.fast.fast(dry)
    original,a,one = m._print_mix(z,dry,None)
    dual,b,two = m._print_mix(z,dry,stage)
    assert one["test"]["passed"] and two["test"]["passed"]
    assert np.array_equal(initial,dry) and not np.array_equal(a,b)
    assert np.max(abs(original-dual))>1.e-5
