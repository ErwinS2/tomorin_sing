import json
import subprocess

import numpy as np
import pytest
import soundfile as sf

from cover import production as p, studio_plugins as vst, fl_stems


def material():
    t=np.arange(p.SR+121)/p.SR
    voice=(.13*np.sin(220*2*np.pi*t)*np.where(t<.55,1.,.22)).astype("f")
    guide=np.tile(voice[:,None],(1,2))
    back=(.14*np.sin(2000*2*np.pi*t[:,None]+[0,.72])).astype("f")
    return guide+back,back,voice,guide,np.full(101,220.),0


@pytest.mark.parametrize("compress,room",[(False,0.),(True,.08)])
def test_native_bus_and_return(monkeypatch,compress,room):
    monkeypatch.setattr(p,"plugin_inserts",lambda *a:pytest.fail("plugin in native mode"))
    args=material()
    mix,wet,dry,band,info=p.render(*args,2,room,compress=compress,mode="native")
    prod=info["production"]
    assert not prod["plugins"] and not prod["fallbacks"]
    assert prod["compressor"]["engine"]==("native" if compress else "off")
    assert 0<prod["masking"]["max_db"]<=1.451
    np.testing.assert_allclose(band[:,0]-band[:,1],args[1][:,0]-args[1][:,1],atol=3e-8)
    np.testing.assert_allclose(mix,(band+wet)*p.audio.gain(info["mix_gain_db"]),atol=1e-7)
    assert info["true_peak_dbtp_4x"]<=-1.199 and info["final_lufs"]<=-12
    delta=wet-dry[:,None]*np.float32(p.audio.gain(2))
    if room:
        assert np.std(delta[:,0]-delta[:,1])>1.e-5
    else:
        assert np.count_nonzero(delta)==0
    json.dumps(info,allow_nan=False)


@pytest.mark.parametrize("failure",[RuntimeError("silent host"),subprocess.TimeoutExpired("vst",1)])
def test_plugin_failure_is_logged_and_rebuilt(monkeypatch,failure):
    def fail(*a):
        raise failure
    monkeypatch.setattr(p,"plugin_inserts",fail)
    a=material()
    *out,m=p.render(*a,0,.08,compress=True)
    native=p.render(*a,0,.08,compress=True,mode="native")
    for x,y in zip(out,native):
        np.testing.assert_array_equal(x,y)
    assert m["production"]["fallbacks"] and not m["production"]["plugins"]


def test_no_duplicate_inserts_and_plate_can_fall_back_separately(monkeypatch):
    def chain(x,params):
        assert params["compress"] and params["room"]==.08
        return x,None,dict(plugins=["Pro-DS","Pro-C 2"],settings={},errors=["no plate"])
    monkeypatch.setattr(p,"plugin_inserts",chain)
    monkeypatch.setattr(p,"native_inserts",lambda *a:pytest.fail("double compression"))
    *_,info=p.render(*material(),0,.08,compress=True)
    prod=info["production"]
    assert prod["compressor"]["engine"]=="Pro-C 2" and prod["reverb"]=="native"
    assert len(prod["fallbacks"])==1


def test_broken_plugin_signals_rejected():
    x=material()[3].T
    gap=x.copy()
    gap[:,:p.SR//5]=0
    for y in (np.zeros_like(x),gap,-x,x[:,:-1],np.full_like(x,np.nan)):
        with pytest.raises(ValueError):
            vst.validate(x,y,"Pro-DS")
    with pytest.raises(ValueError):
        vst.validate(x,x,"ValhallaPlate")
    vst.validate(x,.93*x,"Pro-C 2")


def test_fl_uses_ducked_backing_at_original_key(tmp_path):
    args=material()
    mix,wet,dry,band,info=p.render(*args,-1,.08,mode="native")
    info.update(lead_only=False,mix_mode="native",backing_semitones=0,vocal_gain_db=-1,
                samples_per_channel=len(dry))
    (tmp_path/"处理记录.json").write_text(json.dumps(info),"utf8")
    for name,data in [("02_原伴奏",args[1]),("05_AI干声",dry),
                      ("06_AI人声混音轨",wet),("07_混音用伴奏",band)]:
        sf.write(tmp_path/(name+".wav"),data,p.SR,subtype="FLOAT")
    folder=fl_stems.export_mix(tmp_path)
    rebuilt=sum(sf.read(folder/key)[0] for key in fl_stems.TRACKS)*p.audio.gain(5)
    np.testing.assert_allclose(rebuilt,mix,atol=2.e-7)
