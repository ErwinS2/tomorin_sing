import json
import numpy as np
import pytest

from cover import audio, fusion as h, production as c


def example():
    n=audio.SR*2+151
    t=np.arange(n)/audio.SR
    direct=(.17*np.sin(220*2*np.pi*t)*np.where(t<1,1.,.42)).astype("f")
    music=(.11*np.sin(1450*2*np.pi*t[:,None]+[0,.65])).astype("f")
    guide=np.tile(direct[:,None],(1,2))
    lead=guide*np.where(t[:,None]<1,.68,1.30).astype("f")
    return (lead+music,music,direct,guide,np.full(201,220.),0),lead


@pytest.fixture
def builtin(monkeypatch):
    def missing(*a):
        raise RuntimeError("offline")
    monkeypatch.setattr(c,"plugin_inserts",missing)
    monkeypatch.setattr(h,"isolated",lambda *a:pytest.fail("must not run a second broken host"))


@pytest.mark.parametrize("comp,room",[(False,0),(True,.08),(True,0),(False,.08)])
def test_printed_stems_and_switches(builtin,comp,room):
    args,lead=example()
    cp=[a.copy() for a in args[:5]]
    ref=c.render(*args,1.5,room,compress=comp)
    observed=[]
    def check(mix,band,info):
        np.testing.assert_array_equal(mix,ref[0])
        np.testing.assert_array_equal(band,ref[3])
        observed.append(True)
    mix,wet,dry,back,m=h.render(*args,1.5,room,compress=comp,original_lead=lead,baseline_check=check)
    assert observed==[True] and m["true_peak_dbtp_4x"]<=-1.19
    assert m["production"]["fallbacks"] and not m["production"]["plugins"]
    f=m["production"]["fusion"]
    assert bool(f["glue"])==comp and f["shared_send"]==bool(room)
    assert f["reference"]["guide_weight"]==.30
    assert len(f["coordination"])==4
    np.testing.assert_allclose(mix,(wet+back)*audio.gain(m["mix_gain_db"]),atol=1.e-7)
    if not room:
        np.testing.assert_allclose(wet[:,0],dry*audio.gain(1.5),atol=1.e-7)
        np.testing.assert_array_equal(wet[:,0],wet[:,1])
        if not comp:
            np.testing.assert_array_equal(back,ref[3])
    else:
        assert -55<f["music_return_relative_db"]<-40
        assert np.std(wet[:,0]-wet[:,1])>1.e-5
    for before,after in zip(cp,args[:5]):
        np.testing.assert_array_equal(before,after)
    json.dumps(m,allow_nan=False)


def test_reference_is_phrase_level_and_bounded():
    (song,band,dry,guide,*_),lead=example()
    ride,spec,meta=h.profile(song,lead,guide,band,dry,.08,True)
    assert ride[30]<ride[-30] and ride.min()>=-1.35 and ride.max()<=1.1
    assert np.max(abs(np.diff(ride)))<.04
    assert .3<=spec["decay"]<=.7 and 5<=spec["pre_ms"]<=15
    no_music=np.zeros_like(band)
    ride,spec,meta=h.profile(song,None,guide,no_music,dry,.08,False)
    assert not np.any(ride) and meta["guide_weight"]==0
    wide=np.column_stack((dry,-dry))
    assert h.profile(wide+band,wide,guide,band,dry,.08,True)[2]["guide_weight"]==.12


def test_linked_glue_reconstruction_without_crossfeed():
    _,x=example()
    x[240:710]=0
    g=np.linspace(.92,1.,len(x),dtype="f")
    y=x*g[:,None]
    curve,err=h.print_bus_gain(x,y)
    assert err < 1e-6
    np.testing.assert_allclose(x*curve[:,None],y,atol=1.e-6)
    y[:,0]*=.94
    with pytest.raises(ValueError):
        h.print_bus_gain(x,y)


def test_vocal_only_and_invalid_guide(builtin):
    args,lead=example()
    with pytest.raises(ValueError):
        h.render(*args,0,.08,original_lead=lead[:-1])
    with pytest.raises(ValueError):
        h.render(*args,0,.08,mode="auto")
    v=list(args)
    v[0]=lead
    v[1]=np.zeros_like(lead)
    m,w,d,b,meta=h.render(*v,0,.08,original_lead=lead,compress=True)
    assert not np.any(b) and np.isfinite(m).all()
    assert not meta["production"]["fusion"]["shared_send"]


def test_local_failed_extra_host_keeps_valid_baseline(monkeypatch):
    args,lead=example()
    def direct(x,params):
        return x,None,dict(plugins=["Pro-DS"],settings={},errors=[])
    def bad(*a):
        raise ValueError("bad")
    monkeypatch.setattr(c,"plugin_inserts",direct)
    monkeypatch.setattr(h,"isolated",bad)
    *_,meta=h.render(*args,0,0,original_lead=lead)
    assert meta["production"]["plugins"]==["Pro-DS"]
    assert "bad" in meta["production"]["fallbacks"][0]
